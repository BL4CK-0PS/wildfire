"""Optional controlled background polling scheduler for NASA FIRMS ingestion.

Multi-worker safety:
- When a `lock_path` is provided, uses a non-blocking advisory file lock
  (`fcntl.flock` on POSIX) so running multiple Uvicorn workers against the same
  SQLite database never spawns duplicate polling schedulers.
- Manual `POST /api/satellite/refresh` calls remain independent of the scheduler.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any, Callable

from .models import IngestionResult

logger = logging.getLogger(__name__)

try:
    import fcntl  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt  # Windows
except ImportError:
    msvcrt = None  # type: ignore[assignment]

# Windows byte-range locks are mandatory, so lock a byte well past the PID text.
_WIN_LOCK_OFFSET = 1024


def _lock_file(fh: Any) -> None:
    """Take a non-blocking exclusive lock; raises OSError when another holder has it."""
    if fcntl is not None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    elif msvcrt is not None:
        fh.seek(_WIN_LOCK_OFFSET)
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)


def _unlock_file(fh: Any) -> None:
    if fcntl is not None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    elif msvcrt is not None:
        fh.seek(_WIN_LOCK_OFFSET)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


class SatelliteScheduler:
    """Single-thread periodic ingestion scheduler with bounded backoff and clean shutdown."""

    def __init__(
        self,
        run_fn: Callable[[], IngestionResult],
        *,
        interval_s: float = 900.0,
        backoff_base_s: float = 30.0,
        backoff_max_s: float = 900.0,
        run_immediately: bool = False,
        lock_path: str | Path | None = None,
    ) -> None:
        self._run_fn = run_fn
        self.interval_s = max(1.0, float(interval_s))
        self.backoff_base_s = max(0.5, float(backoff_base_s))
        self.backoff_max_s = max(self.backoff_base_s, float(backoff_max_s))
        self.run_immediately = run_immediately
        self.lock_path = Path(lock_path) if lock_path is not None else None

        self._lock = Lock()
        self._stop_event = Event()
        self._thread: Thread | None = None
        self._lock_fh: Any | None = None
        self._role = "disabled"  # disabled | leader | standby
        self._consecutive_failures = 0

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    @property
    def role(self) -> str:
        with self._lock:
            return self._role

    def _acquire_process_lock(self) -> bool:
        if self.lock_path is None:
            return True
        try:
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            fh = open(self.lock_path, "a+", encoding="utf-8")
            try:
                _lock_file(fh)
            except OSError:
                fh.close()
                return False
            fh.seek(0)
            fh.truncate()
            fh.write(f"{os.getpid()}\n")
            fh.flush()
            self._lock_fh = fh
            return True
        except OSError as exc:
            logger.warning("Could not acquire scheduler lock (%s); running in standby.", type(exc).__name__)
            return False

    def _release_process_lock(self) -> None:
        fh = self._lock_fh
        self._lock_fh = None
        if fh is None:
            return
        try:
            _unlock_file(fh)
        except OSError:
            pass
        try:
            fh.close()
        except OSError:
            pass

    def start(self) -> bool:
        """Start the background scheduler thread if not already running and lock is won."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            if not self._acquire_process_lock():
                self._role = "standby"
                logger.info(
                    "Another worker already holds the satellite scheduler lock (%s); staying standby.",
                    self.lock_path,
                )
                return False
            self._stop_event.clear()
            self._consecutive_failures = 0
            self._role = "leader"
            thread = Thread(
                target=self._loop,
                name="fireline-satellite-scheduler",
                daemon=True,
            )
            self._thread = thread
            thread.start()
            logger.info("Satellite scheduler started (interval=%.0fs).", self.interval_s)
            return True

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the scheduler to stop, wait for clean exit, and release process lock."""
        with self._lock:
            thread = self._thread
            self._stop_event.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        with self._lock:
            if self._thread is thread and (thread is None or not thread.is_alive()):
                self._thread = None
                self._release_process_lock()
                self._role = "disabled"

    def _next_wait_s(self, failed: bool) -> float:
        if not failed:
            self._consecutive_failures = 0
            return self.interval_s
        self._consecutive_failures += 1
        delay = self.backoff_base_s * (2 ** min(self._consecutive_failures - 1, 6))
        return min(delay, self.backoff_max_s)

    def _loop(self) -> None:
        wait_s = 0.0 if self.run_immediately else self.interval_s
        while not self._stop_event.is_set():
            if wait_s > 0 and self._stop_event.wait(timeout=wait_s):
                break
            if self._stop_event.is_set():
                break

            failed = False
            try:
                result = self._run_fn()
                if result.status == "failed":
                    failed = True
                elif result.status == "not_configured":
                    failed = False
                elif result.status == "busy":
                    # Another manual refresh is active; retry after normal interval.
                    failed = False
            except Exception as exc:
                failed = True
                logger.warning("Scheduled satellite ingestion error: %s", type(exc).__name__)

            wait_s = self._next_wait_s(failed)
