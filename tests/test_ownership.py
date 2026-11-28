"""Tests for bounded writer lock waiting in analyzer.persistence.ownership."""

from __future__ import annotations

import threading
import time

import pytest

from analyzer.persistence.database import Database
from analyzer.persistence.ownership import OwnershipError, database_owner


def test_wait_seconds_zero_fails_immediately_when_another_thread_holds_lock(tmp_path):
    db_path = tmp_path / "nonblocking.duckdb"
    acquired = threading.Event()
    release = threading.Event()

    def holder():
        with database_owner(db_path, "holder"):
            acquired.set()
            release.wait(timeout=5.0)

    thread = threading.Thread(target=holder)
    thread.start()
    assert acquired.wait(timeout=5.0)
    try:
        start = time.monotonic()
        with pytest.raises(OwnershipError, match="writer owner"):
            with database_owner(db_path, "contender", wait_seconds=0.0):
                pass
        assert time.monotonic() - start < 0.25
    finally:
        release.set()
        thread.join(timeout=5.0)


def test_bounded_wait_succeeds_when_lock_releases_within_timeout(tmp_path):
    db_path = tmp_path / "bounded-success.duckdb"
    acquired = threading.Event()

    def holder():
        with database_owner(db_path, "holder"):
            acquired.set()
            time.sleep(0.2)

    thread = threading.Thread(target=holder)
    thread.start()
    assert acquired.wait(timeout=5.0)
    try:
        with Database(db_path, wait_seconds=2.0) as db:
            assert db.conn.execute("SELECT 1").fetchone() == (1,)
    finally:
        thread.join(timeout=5.0)


def test_bounded_wait_times_out_when_lock_stays_held(tmp_path):
    db_path = tmp_path / "bounded-timeout.duckdb"
    acquired = threading.Event()
    release = threading.Event()

    def holder():
        with database_owner(db_path, "holder"):
            acquired.set()
            release.wait(timeout=5.0)

    thread = threading.Thread(target=holder)
    thread.start()
    assert acquired.wait(timeout=5.0)
    try:
        start = time.monotonic()
        with pytest.raises(OwnershipError, match="after waiting"):
            with database_owner(
                db_path, "contender", wait_seconds=0.3, poll_interval=0.05
            ):
                pass
        elapsed = time.monotonic() - start
        assert 0.25 <= elapsed < 2.0
    finally:
        release.set()
        thread.join(timeout=5.0)


def test_same_thread_reentrant_lock_fails_immediately_without_waiting(tmp_path):
    db_path = tmp_path / "reentrant.duckdb"
    with Database(db_path):
        start = time.monotonic()
        with pytest.raises(OwnershipError, match="writer owner"):
            Database(db_path, wait_seconds=30.0)
        assert time.monotonic() - start < 0.25
