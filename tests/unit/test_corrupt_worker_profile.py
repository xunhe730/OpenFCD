"""An unreadable worker profile is ignored, so that a run can go on without it."""

from __future__ import annotations

from pathlib import Path

import pytest

from openfcd.performance import load_verified_worker_profile, profile_path


@pytest.mark.parametrize("content", ["[]", "3", "null", '"text"', "{", "{}"])
def test_corrupt_profile_is_ignored(tmp_path: Path, content: str) -> None:
    path = profile_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(content)
    assert load_verified_worker_profile(tmp_path, {}) is None
