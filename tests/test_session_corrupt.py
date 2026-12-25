"""FileSessionStore robustness against corrupt session.json.

When session.json is unreadable (half-written JSON,
non-UTF8 bytes, or a permission denial), opening the session must not
crash the GUI — it should fall back to an empty session and log a
warning.
"""

from __future__ import annotations

import json
import logging

from openfcd.io.store import FileSessionStore


def _seed_project(dir_path):
    """Bootstrap a minimal .ofcd directory to re-open."""
    store = FileSessionStore.new(dir_path, "corrupt-test")
    store.close()
    # Sanity check: session.json was created by .new()
    assert (dir_path / "session.json").exists()
    return dir_path


def _assert_empty_session(store: FileSessionStore) -> None:
    assert store.last_run_id is None
    # Loaded scenes_order is empty → scenes list is empty
    assert store.scenes == []


def test_open_with_half_written_json(tmp_path, caplog):
    """Truncated JSON triggers JSONDecodeError → fallback + warning."""
    ofcd = _seed_project(tmp_path / "proj.ofcd")
    (ofcd / "session.json").write_text('{"scenes_order": [')

    with caplog.at_level(logging.WARNING, logger="openfcd.io.store"):
        store = FileSessionStore.open(ofcd)

    _assert_empty_session(store)
    assert any("session.json" in rec.message for rec in caplog.records)


def test_open_with_non_utf8_bytes(tmp_path, caplog):
    """Non-UTF8 bytes raise UnicodeDecodeError → fallback + warning."""
    ofcd = _seed_project(tmp_path / "proj.ofcd")
    (ofcd / "session.json").write_bytes(b"\xff\xfe\x00\x01not-utf8")

    with caplog.at_level(logging.WARNING, logger="openfcd.io.store"):
        store = FileSessionStore.open(ofcd)

    _assert_empty_session(store)
    assert any("session.json" in rec.message for rec in caplog.records)


def test_open_with_unreadable_session(tmp_path, caplog, monkeypatch):
    """OSError from read_text (e.g. permission) → fallback + warning.

    The failure is simulated rather than set with chmod, because chmod 000 is
    flaky under various test runners and ignored by root.
    """
    ofcd = _seed_project(tmp_path / "proj.ofcd")

    real_read_text = type(ofcd / "session.json").read_text

    def boom(self, *args, **kwargs):
        if self.name == "session.json":
            raise OSError("simulated permission error")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr("pathlib.Path.read_text", boom)

    with caplog.at_level(logging.WARNING, logger="openfcd.io.store"):
        store = FileSessionStore.open(ofcd)

    _assert_empty_session(store)
    assert any("session.json" in rec.message for rec in caplog.records)


def test_save_over_corrupt_session_recovers(tmp_path, caplog):
    """A corrupt session.json must not block subsequent save() either."""
    ofcd = _seed_project(tmp_path / "proj.ofcd")
    (ofcd / "session.json").write_text("{not valid json")

    with caplog.at_level(logging.WARNING, logger="openfcd.io.store"):
        store = FileSessionStore.open(ofcd)
        store.save()

    # After save() the file is valid JSON again.
    data = json.loads((ofcd / "session.json").read_text())
    assert data.get("scenes_order") == []
