"""Local persistence layer for LocalMesh."""

from localmesh.storage.db import SessionStore, default_db_path

__all__ = ["SessionStore", "default_db_path"]
