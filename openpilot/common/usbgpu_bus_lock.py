from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Iterator

try:
  import fcntl
except ImportError:  # pragma: no cover - Windows development fallback
  fcntl = None  # type: ignore[assignment]


USBGPU_BUS_LOCK_PATH = "/tmp/carrot_usbgpu_bus.lock"

_process_lock = threading.RLock()
_thread_state = threading.local()
_lock_fd: int | None = None
_lock_pid: int | None = None
LOCK_WAIT_LOG_SECONDS = float(os.environ.get("USBGPU_LOCK_LOG_SECONDS", "0.25"))


class UsbGpuBusLockTimeout(TimeoutError, RuntimeError):
  pass


def _reset_after_fork() -> None:
  global _process_lock, _thread_state, _lock_fd, _lock_pid

  if _lock_fd is not None:
    with contextlib.suppress(OSError):
      os.close(_lock_fd)
  _process_lock = threading.RLock()
  _thread_state = threading.local()
  _lock_fd = None
  _lock_pid = None


if hasattr(os, "register_at_fork"):
  os.register_at_fork(after_in_child=_reset_after_fork)


def _shared_lock_fd() -> int:
  global _lock_fd, _lock_pid

  pid = os.getpid()
  if _lock_fd is None or _lock_pid != pid:
    if _lock_fd is not None:
      with contextlib.suppress(OSError):
        os.close(_lock_fd)
    _lock_fd = os.open(USBGPU_BUS_LOCK_PATH, os.O_CREAT | os.O_RDWR, 0o666)
    _lock_pid = pid
  return _lock_fd


@contextlib.contextmanager
def usbgpu_bus_lock(timeout: float | None = None, operation: str = "usb") -> Iterator[None]:
  """Serialize Chestnut and external-display USB transfers across processes."""
  started = time.monotonic()
  deadline = None if timeout is None else started + max(0.0, timeout)
  acquired = _process_lock.acquire(timeout=-1 if deadline is None else max(0.0, deadline - time.monotonic()))
  if not acquired:
    raise UsbGpuBusLockTimeout(f"timed out waiting for in-process {operation} USB lock")

  try:
    depth = getattr(_thread_state, "depth", 0)
    if depth == 0 and fcntl is not None:
      while True:
        try:
          fcntl.flock(_shared_lock_fd(), fcntl.LOCK_EX if deadline is None else fcntl.LOCK_EX | fcntl.LOCK_NB)
          break
        except BlockingIOError as exc:
          remaining = None if deadline is None else deadline - time.monotonic()
          if remaining is not None and remaining <= 0:
            raise UsbGpuBusLockTimeout(
              f"timed out waiting for cross-process {operation} USB lock after {timeout:g}s"
            ) from exc
          time.sleep(min(0.01, remaining) if remaining is not None else 0.01)
    _thread_state.depth = depth + 1
    try:
      yield
    finally:
      next_depth = _thread_state.depth - 1
      _thread_state.depth = next_depth
      if next_depth == 0 and fcntl is not None:
        fcntl.flock(_shared_lock_fd(), fcntl.LOCK_UN)
      elapsed = time.monotonic() - started
      if elapsed >= LOCK_WAIT_LOG_SECONDS:
        print(f"usbgpu_bus_lock: {operation} held/waited {elapsed:.3f}s", flush=True)
  finally:
    _process_lock.release()
