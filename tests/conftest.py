"""Shared test fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path_factory, monkeypatch):
    """Never read the developer's real ~/.localmesh (paired peers, token, models, catalog override).

    Without this, a test app built without an explicit db_path loaded the real mesh_state.json and
    delegated requests to a real paired machine, hanging the suite whenever that peer was busy.
    """
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    for var in ("LOCALMESH_MODELS_YAML", "LOCALMESH_TOKEN", "OLLAMA_MODELS", "LOCALMESH_MTP"):
        monkeypatch.delenv(var, raising=False)
