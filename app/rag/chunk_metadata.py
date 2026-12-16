"""Persistent metadata for existing five-column Milvus collections.

The vector ID is the join key. Old vectors without a companion row still work.
"""
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from app.core.config import get_settings


def _connect():
    root = Path(get_settings().MILVUS_DATA_DIR)
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "chunks.sqlite3", timeout=10)
    db.execute("CREATE TABLE IF NOT EXISTS chunks (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
    return db


def update(ids, metadata=None):
    with closing(_connect()) as db, db:
        if metadata is None:
            db.executemany("DELETE FROM chunks WHERE id=?", ((i,) for i in ids))
        else:
            fields = ("file_id", "chunk_index", "parent_text", "page_start", "page_end",
                      "section_path", "parser_name", "version", "parent_id", "chunk_id")
            db.executemany("INSERT OR REPLACE INTO chunks VALUES (?,?)", (
                (i, json.dumps({k: m[k] for k in fields if k in m}, default=str, ensure_ascii=False))
                for i, m in zip(ids, metadata, strict=True)
            ))
        db.execute("PRAGMA user_version = %d" % ((db.execute("PRAGMA user_version").fetchone()[0] + 1) % 2147483647))


def generation():
    with closing(_connect()) as db:
        return db.execute("PRAGMA user_version").fetchone()[0]


def load(ids):
    rows = {}
    if not ids:
        return rows
    with closing(_connect()) as db:
        for start in range(0, len(ids), 500):
            group = ids[start:start + 500]
            rows.update((key, json.loads(value)) for key, value in db.execute(
                "SELECT id,data FROM chunks WHERE id IN (" + ",".join("?" * len(group)) + ")", group
            ))
    return rows
