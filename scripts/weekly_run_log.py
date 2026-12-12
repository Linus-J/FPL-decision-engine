"""Durable logging for scripts/run_weekly.py.

Every weekly run leaves two artefacts under ``logs/weekly/`` (gitignored):

* ``<UTC timestamp>.log`` -- the full transcript: run_weekly's own log lines
  AND everything each child script printed, in order. Before this, a child's
  output went only to the terminal it was started from, so a failure noticed a
  week later had nothing left to read.
* ``history.jsonl`` -- one JSON object per run: each step's exit code,
  duration, warning/error line counts, a few sample lines, and its
  post-condition result. This is the file that shows a problem that persists
  over time. The Understat outage (from about 2026-10-31) showed up as the
  same post-condition warning every week, and nothing compared one week's run
  with the next. ``scripts/weekly_history.py`` reads it.

Child output is streamed line by line (tee), not captured and dumped at the
end, so long steps such as run_agent.py and the simulation batch still show
progress live.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import re
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

logger = logging.getLogger(__name__)

HISTORY_FILENAME = "history.jsonl"
CHILD_LOGGER_NAME = "run_weekly.child"
MAX_SAMPLE_LINES = 8
MAX_SAMPLE_CHARS = 300
EOF_GRACE_S = 5.0
INTERRUPT_GRACE_S = 10.0

# A level token near the start of a line, in any of the formats the child
# scripts use: "2026-12-03 10:00:00 WARNING name: msg", "WARNING name: msg",
# "WARNING:root:msg", or a timestamp with ",ms". Anchored to the line start
# so a message that merely mentions "error" mid-sentence is not counted.
_LEVEL_RE = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}[ T][\d:.,]+\s+)?\[?(WARNING|ERROR|CRITICAL)\b"
)
_TRACEBACK_MARKER = "Traceback (most recent call last)"


@dataclass
class StepOutput:
    """What a child process did, as seen from its output stream."""

    exit_code: int
    duration_s: float
    warning_lines: int = 0
    error_lines: int = 0
    tracebacks: int = 0
    samples: list[str] = field(default_factory=list)
    # Set while inside a traceback, so its final "SomeError: message" line --
    # not the uninformative header -- becomes the sample.
    in_traceback: bool = False


@dataclass
class StepRecord:
    """One pipeline step in the run history."""

    name: str
    exit_code: int | None = None
    duration_s: float | None = None
    warning_lines: int = 0
    error_lines: int = 0
    tracebacks: int = 0
    samples: list[str] = field(default_factory=list)
    skipped: str | None = None  # reason, when the step deliberately did not run
    postcondition_label: str | None = None
    postcondition_count: int | None = None
    postcondition_warning: str | None = None
    # The decision no longer reads this step's output (2026-12-12: Understat,
    # once xG comes from Opta). It still runs, and its failures are still
    # recorded and listed, but they do not mark the run degraded -- a status
    # that is degraded every week hides the week something real breaks.
    advisory: bool = False

    @property
    def failed(self) -> bool:
        """Non-zero exit, or its post-condition found no data.

        ERROR lines and tracebacks alone do NOT count. The scrapers retry and
        log each failed attempt, so a step that recovered would otherwise mark
        every week degraded and bury real failures in noise. They are reported
        separately as ``noisy``.
        """
        if self.skipped:
            return False
        return bool(self.exit_code not in (0, None) or self.postcondition_warning)

    @property
    def problem(self) -> bool:
        """A failure that degrades the run: ``failed`` and not advisory."""
        return self.failed and not self.advisory

    @property
    def noisy(self) -> bool:
        """Exited cleanly but logged errors or tracebacks on the way."""
        return not self.skipped and not self.failed and bool(self.error_lines or self.tracebacks)


@dataclass
class RunRecord:
    """One run_weekly invocation, written as a single line of history.jsonl."""

    started_at: str
    argv: list[str]
    season: str
    log_file: str
    git_sha: str | None = None
    git_dirty: bool | None = None
    target_gw: int | None = None
    current_gw: int | None = None
    finished_at: str | None = None
    duration_s: float | None = None
    status: str = "running"
    steps: list[StepRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def postcondition_warnings(self) -> list[str]:
        return [s.postcondition_warning for s in self.steps if s.postcondition_warning]

    def step(self, name: str) -> StepRecord | None:
        return next((s for s in self.steps if s.name == name), None)

    def finalise(self, started_monotonic: float, *, status: str | None = None) -> None:
        """Stamp the end time and work out the overall status.

        ``error``: the decision or the simulation batch exited non-zero.
        ``degraded``: a best-effort step failed, left no data, or logged
        errors, but the decision itself was made. ``ok``: none of that.
        An explicit ``status`` (interrupted, crashed) wins over all three.
        """
        self.finished_at = utc_now_iso()
        self.duration_s = round(time.monotonic() - started_monotonic, 1)
        if status is not None:
            self.status = status
            return
        critical = {"scripts/run_agent.py", "scripts/run_simulations.py"}
        if any(s.name in critical and s.exit_code not in (0, None) for s in self.steps):
            self.status = "error"
        elif any(s.problem for s in self.steps):
            self.status = "degraded"
        else:
            self.status = "ok"


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def default_log_dir(repo_root: Path) -> Path:
    """``$FPL_WEEKLY_LOG_DIR`` if set, else ``<repo>/logs/weekly``."""
    override = os.environ.get("FPL_WEEKLY_LOG_DIR")
    return Path(override) if override else repo_root / "logs" / "weekly"


class _PassthroughFormatter(logging.Formatter):
    """Formats run_weekly's own records normally; child lines verbatim (they
    already carry the child's own timestamp and level)."""

    def format(self, record: logging.LogRecord) -> str:
        if getattr(record, "child_line", False):
            return record.getMessage()
        return super().format(record)


@dataclass
class LogSession:
    """The handlers a run installed, so they can be removed again."""

    log_path: Path
    file_handler: logging.Handler
    console_handler: logging.Handler

    def close(self) -> None:
        logging.getLogger().removeHandler(self.file_handler)
        child = logging.getLogger(CHILD_LOGGER_NAME)
        child.removeHandler(self.file_handler)
        child.removeHandler(self.console_handler)
        self.file_handler.close()


def start_log_session(log_dir: Path, stamp: str) -> LogSession:
    """Attach a transcript file to the root logger and set up the child-line logger.

    The root logger keeps whatever console handler it already has. Child lines
    go through their own non-propagating logger so the console shows them
    verbatim instead of wrapped in run_weekly's timestamp and level.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{stamp}.log"
    formatter = _PassthroughFormatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logging.getLogger().addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    child = logging.getLogger(CHILD_LOGGER_NAME)
    child.setLevel(logging.INFO)
    child.propagate = False
    child.addHandler(file_handler)
    child.addHandler(console_handler)
    return LogSession(log_path=log_path, file_handler=file_handler, console_handler=console_handler)


def _classify(line: str, out: StepOutput) -> None:
    stripped = line.strip()
    if not stripped:
        return
    if out.in_traceback:
        # Frames are indented; the first unindented line ends the traceback
        # and carries the exception type and message -- the useful sample.
        if line[:1] in (" ", "\t"):
            return
        out.in_traceback = False
        if _TRACEBACK_MARKER not in stripped and len(out.samples) < MAX_SAMPLE_LINES:
            out.samples.append(stripped[:MAX_SAMPLE_CHARS])
            return
    is_warning = False
    if _TRACEBACK_MARKER in stripped:
        out.tracebacks += 1
        out.in_traceback = True
        return
    match = _LEVEL_RE.match(stripped)
    if match is None:
        return
    is_warning = match.group(1) == "WARNING"
    if is_warning:
        out.warning_lines += 1
    else:
        out.error_lines += 1
    # Warnings may take at most half the sample slots: a step that logs 200
    # "player not matched" warnings must not push its final traceback out.
    if is_warning and out.warning_lines > MAX_SAMPLE_LINES // 2:
        return
    if len(out.samples) < MAX_SAMPLE_LINES:
        out.samples.append(stripped[:MAX_SAMPLE_CHARS])


def _decode(raw: bytes) -> str:
    """One output line. Carriage-return progress bars (tqdm, SeleniumBase)
    redraw in place, so only the final state of the line is kept -- one
    transcript line per bar rather than one per redraw."""
    text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
    return text.rsplit("\r", 1)[-1] if "\r" in text else text


def _pump(stream: BinaryIO, lines: queue.Queue[bytes | None]) -> None:
    try:
        for raw in iter(stream.readline, b""):
            lines.put(raw)
    except (OSError, ValueError):
        pass  # pipe closed underneath us during shutdown
    finally:
        lines.put(None)


def stream_subprocess(
    args: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    out: StepOutput | None = None,
) -> StepOutput:
    """Run ``args``, echoing every output line to console and transcript as it
    arrives, and count the warning/error lines on the way past.

    stderr is merged into stdout so the transcript keeps the child's own
    ordering. PYTHONUNBUFFERED is forced so print() output from a Python
    child is not held back in a pipe buffer until it exits.

    Pass ``out`` to have it filled in place: if the run is interrupted, the
    caller still holds the partial counts for the step that was in flight.

    The pipe is read on a thread. Once the child itself has exited, reading
    stops after ``EOF_GRACE_S`` even if a grandchild (an orphaned Chromium)
    still holds the write end open -- otherwise the pipeline would hang until
    the browser died.

    On Ctrl-C the child (which gets the same SIGINT) is given
    ``INTERRUPT_GRACE_S`` to shut down, with its output still drained into
    the transcript, and is then killed rather than left running.
    """
    child_logger = logging.getLogger(CHILD_LOGGER_NAME)
    child_env = {**(env if env is not None else os.environ), "PYTHONUNBUFFERED": "1"}
    started = time.monotonic()
    if out is None:
        out = StepOutput(exit_code=-1, duration_s=0.0)
    try:
        proc = subprocess.Popen(
            args, cwd=cwd, env=child_env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    except OSError as exc:
        logger.error("Could not start %s: %s", args[:2], exc)
        out.exit_code = -1
        out.error_lines += 1
        out.samples.append(f"could not start: {exc}"[:MAX_SAMPLE_CHARS])
        out.duration_s = round(time.monotonic() - started, 1)
        return out

    lines: queue.Queue[bytes | None] = queue.Queue()
    reader = threading.Thread(target=_pump, args=(proc.stdout, lines), daemon=True)
    reader.start()

    def emit(raw: bytes) -> None:
        line = _decode(raw)
        child_logger.info(line, extra={"child_line": True})
        _classify(line, out)

    def drain(deadline: float) -> None:
        """Emit lines until EOF or ``deadline`` (monotonic)."""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            try:
                raw = lines.get(timeout=min(remaining, 0.2))
            except queue.Empty:
                continue
            if raw is None:
                return
            emit(raw)

    try:
        exited_at: float | None = None
        while True:
            try:
                raw = lines.get(timeout=0.2)
            except queue.Empty:
                raw = b""
            if raw is None:
                break
            if raw:
                emit(raw)
            if proc.poll() is not None:
                exited_at = exited_at or time.monotonic()
                if time.monotonic() - exited_at >= EOF_GRACE_S:
                    logger.warning(
                        "%s exited but its output pipe is still held open (a "
                        "leftover child process?) -- no longer waiting for it",
                        args[1] if len(args) > 1 else args[0],
                    )
                    break
        out.exit_code = proc.wait()
    except BaseException:
        # KeyboardInterrupt (or anything else): give the child a bounded
        # chance to finish its own shutdown, keep its last words, then kill.
        drain(time.monotonic() + INTERRUPT_GRACE_S)
        if proc.poll() is None:
            logger.warning("Killing %s after interrupt", args[1] if len(args) > 1 else args[0])
            proc.kill()
        out.exit_code = proc.wait()
        out.duration_s = round(time.monotonic() - started, 1)
        raise
    out.duration_s = round(time.monotonic() - started, 1)
    return out


def append_history(history_path: Path, record: RunRecord) -> None:
    """Append one run to history.jsonl. A failure here is logged, never raised:
    losing a history line must not turn a finished run into a crash."""
    try:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = asdict(record)
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, sort_keys=True) + "\n")
    except OSError as exc:
        logger.error("Could not append run history to %s: %s", history_path, exc)


def read_history(history_path: Path) -> list[dict[str, Any]]:
    """Every run in history.jsonl, oldest first. Unparseable lines are skipped
    with a warning rather than hiding the rest of the history."""
    if not history_path.exists():
        return []
    runs: list[dict[str, Any]] = []
    for lineno, line in enumerate(history_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            runs.append(json.loads(line))
        except json.JSONDecodeError as exc:
            logger.warning("%s:%d is not valid JSON (%s), skipped", history_path, lineno, exc)
    return runs
