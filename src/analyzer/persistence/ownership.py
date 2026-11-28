"""Single-host writer ownership and explicit immutable read publication."""
from __future__ import annotations

import fcntl
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path

_HELD_BY_THREAD = threading.local()


class OwnershipError(RuntimeError):
    pass


def _thread_held_locks() -> set[Path]:
    held = getattr(_HELD_BY_THREAD, "paths", None)
    if held is None:
        held = set()
        _HELD_BY_THREAD.paths = held
    return held


def _path(db_path) -> Path:
    return Path(db_path).expanduser().resolve()


def _lock_path(db_path) -> Path:
    return _path(db_path).with_suffix(_path(db_path).suffix + ".owner.lock")


def publication_pointer(db_path) -> Path:
    return _path(db_path).with_suffix(_path(db_path).suffix + ".published.json")


@contextmanager
def database_owner(
    db_path, purpose, wait_seconds: float = 30.0, *, poll_interval: float = 0.25
):
    """Acquire writer ownership before connecting, waiting up to ``wait_seconds``.

    Pass ``wait_seconds=0.0`` for immediate non-blocking acquisition. Re-entrant
    acquisition on the same thread fails immediately instead of deadlocking.
    """
    if wait_seconds < 0:
        raise ValueError("wait_seconds must be non-negative")
    if poll_interval <= 0:
        raise ValueError("poll_interval must be positive")
    if str(db_path) == ":memory:":
        yield None
        return
    path = _path(db_path)
    lock_path = _lock_path(path)
    held = _thread_held_locks()
    if lock_path in held:
        raise OwnershipError(
            f"Database already has a writer owner: {path} "
            f"(requested by: {purpose}). "
            "One writer at a time: this thread already holds the owner lock; "
            "reuse the existing writer instead of opening a second one."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lease:
        start = time.monotonic()
        deadline = start + wait_seconds
        while True:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as exc:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    waited = time.monotonic() - start
                    wait_note = f" after waiting {waited:.1f}s" if wait_seconds > 0 else ""
                    raise OwnershipError(
                        f"Database already has a writer owner: {path} "
                        f"(requested by: {purpose}){wait_note}. "
                        "One writer at a time: wait for it to release the owner lock and "
                        "retry; never bypass the lock. Readers are not affected, they use "
                        "the published snapshot."
                    ) from exc
                time.sleep(min(poll_interval, remaining))
        held.add(lock_path)
        try:
            yield lease
        finally:
            held.discard(lock_path)
            fcntl.flock(lease, fcntl.LOCK_UN)


def publication_state(db_path) -> dict:
    if str(db_path) == ":memory:":
        return {"published": False, "owner_active": False}
    pointer = publication_pointer(db_path)
    state = {"published": False}
    if pointer.exists():
        state = json.loads(pointer.read_text())
        path = Path(state["path"])
        if not path.is_file():
            raise OwnershipError(f"Published snapshot is missing: {path}")
        state["published"] = True
    lock = _lock_path(db_path)
    active = False
    if lock.exists():
        with lock.open("r") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                active = True
            else:
                fcntl.flock(lease, fcntl.LOCK_UN)
    return {**state, "owner_active": active}


def resolve_read_path(db_path) -> Path:
    if str(db_path) == ":memory:":
        return Path(":memory:")
    state = publication_state(db_path)
    if state["published"]:
        return Path(state["path"])
    if state["owner_active"]:
        raise OwnershipError("Writer active and no published snapshot exists")
    return _path(db_path)
