"""Cooperative single-writer ownership and update-boundary shutdown.

The lock file is deliberately persistent: removing a lock file after unlocking
would let a waiter and a new writer lock different inodes.  The OS lock, not
this file's existence or a PID, represents ownership and is released on process
exit, including a hard kill.  All cooperating writers must use this protocol;
it cannot prevent an unrelated program from modifying or deleting run files.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
import signal
import stat
import threading
import warnings
from types import FrameType
from typing import Any


LOCK_NAME = ".h3x.lock"


class RunDirectoryBusyError(RuntimeError):
    """Another cooperating writer currently owns this output directory."""


class RunDirectory:
    """Nonblocking, process-lifetime OS lock for a single output directory.

    Creating the directory and opening the lock file are the only operations
    before acquiring the lock.  Inspecting run contents and writing any other
    file must happen inside the context.  A harmless empty lock file remains
    after release, avoiding both stale-PID locks and lock-file unlink races.
    """

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path).expanduser().resolve()
        self._fd: int | None = None

    def __enter__(self) -> RunDirectory:
        if self._fd is not None:
            raise RuntimeError("run directory lock is already held")
        self.path.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self.path / LOCK_NAME, flags, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError(f"run lock is not a regular file: {self.path / LOCK_NAME}")
            if os.name == "nt":
                import msvcrt

                # Lock one byte from offset zero, including for an empty file.
                # Windows permits locking a byte past EOF.  Never truncate or
                # unlink this file, even after the lock has been released.
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK) or getattr(exc, "winerror", None) in (33, 36):
                raise RunDirectoryBusyError(f"output_dir is locked by another writer: {self.path}") from exc
            raise
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return self

    def require_empty_for_new_run(self) -> None:
        """Reject any pre-existing content unless the caller explicitly resumes."""
        if self._fd is None:
            raise RuntimeError("run directory must be locked before inspecting it")
        entries = sorted(entry.name for entry in self.path.iterdir() if entry.name != LOCK_NAME)
        if entries:
            example = ", ".join(repr(name) for name in entries[:3])
            raise FileExistsError(
                f"output_dir already contains run data ({example}): {self.path}; "
                "use an explicit resume or choose an empty output_dir"
            )

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


class UpdateBoundarySignals:
    """Defer SIGINT/SIGTERM until the trainer has committed an entire update.

    Python only permits installing handlers in the main thread.  Existing
    handlers are restored even on errors.  A trainer running in another thread
    cannot own process signal handlers, so it warns rather than pretending that
    OS signals will be deferred there.
    """

    def __init__(self) -> None:
        self.requested: int | None = None
        self._previous: dict[int, Any] = {}

    def _request(self, signum: int, frame: FrameType | None) -> None:
        if self.requested is None:
            self.requested = signum

    def __enter__(self) -> UpdateBoundarySignals:
        if threading.current_thread() is not threading.main_thread():
            warnings.warn(
                "training outside the main thread cannot defer SIGINT/SIGTERM to an update boundary",
                RuntimeWarning,
                stacklevel=2,
            )
            return self
        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                self._previous[signum] = signal.getsignal(signum)
                signal.signal(signum, self._request)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for signum, previous in self._previous.items():
            signal.signal(signum, previous)
        self._previous.clear()
