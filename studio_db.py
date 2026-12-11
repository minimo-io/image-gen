"""SQLite persistence for Local Image Studio.

Generated media remains in the filesystem. SQLite owns application metadata and
records stable, per-user relationships to media files.
"""
from __future__ import annotations

import hashlib
import json
import mimetypes
import shutil
import sqlite3
import time
import uuid
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 9
LOCAL_USER_ID = "local"


def _now() -> int:
    return int(time.time())


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class StudioStore:
    def __init__(self, database: Path, outputs: Path, prompt_vault: Path):
        self.database = Path(database)
        self.outputs = Path(outputs)
        self.prompt_vault = Path(prompt_vault)

    def connect(self) -> sqlite3.Connection:
        self.database.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.database, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    @contextmanager
    def connection(self):
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()

    def _preserve_legacy_files(self) -> None:
        """Keep a byte-for-byte copy before the first import; never move/delete."""
        backup = self.database.parent / "legacy-backup"
        backup.mkdir(parents=True, exist_ok=True)
        for sidecar in self.outputs.glob("*.json"):
            target = backup / sidecar.name
            if not target.exists():
                shutil.copy2(sidecar, target)
        if self.prompt_vault.exists():
            target = backup / self.prompt_vault.name
            if not target.exists():
                shutil.copy2(self.prompt_vault, target)

    def initialize(self) -> None:
        self.outputs.mkdir(parents=True, exist_ok=True)
        self._preserve_legacy_files()
        with self.connection() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"Database schema version {version} is newer than supported "
                    f"version {SCHEMA_VERSION}"
                )
            if version == 0:
                self._create_schema(conn)
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                version = SCHEMA_VERSION
            if version < 2:
                columns = {
                    row["name"] for row in conn.execute("PRAGMA table_info(source_assets)")
                }
                if "deleted_at" not in columns:
                    conn.execute("ALTER TABLE source_assets ADD COLUMN deleted_at INTEGER")
                version = 2
                conn.execute("PRAGMA user_version = 2")
            if version < 3:
                columns = {
                    row["name"] for row in conn.execute("PRAGMA table_info(source_assets)")
                }
                if "total_uses" not in columns:
                    conn.execute(
                        "ALTER TABLE source_assets ADD COLUMN total_uses INTEGER NOT NULL DEFAULT 0"
                    )
                conn.execute(
                    """UPDATE source_assets SET total_uses=(
                       SELECT COUNT(DISTINCT output_filename) FROM image_sources
                       WHERE image_sources.asset_id=source_assets.id)"""
                )
                self._create_asset_usage_trigger(conn)
                version = 3
                conn.execute("PRAGMA user_version = 3")
            if version < 4:
                columns = {
                    row["name"] for row in conn.execute("PRAGMA table_info(images)")
                }
                if "source_use_count" not in columns:
                    conn.execute(
                        "ALTER TABLE images ADD COLUMN source_use_count INTEGER NOT NULL DEFAULT 0"
                    )
                conn.execute(
                    """UPDATE images SET source_use_count=(
                       SELECT COUNT(DISTINCT output_filename) FROM image_sources
                       WHERE image_sources.source_filename=images.filename)"""
                )
                self._create_gallery_usage_trigger(conn)
                version = 4
                conn.execute("PRAGMA user_version = 4")
            if version < 5:
                self._create_generation_runs_schema(conn)
                self._backfill_generation_runs(conn)
                version = 5
                conn.execute("PRAGMA user_version = 5")
            if version < 6:
                columns = {
                    row["name"] for row in conn.execute("PRAGMA table_info(generation_runs)")
                }
                if "user_id" not in columns:
                    conn.execute(
                        "ALTER TABLE generation_runs ADD COLUMN user_id TEXT REFERENCES users(id)"
                    )
                conn.execute(
                    "UPDATE generation_runs SET user_id=? WHERE user_id IS NULL",
                    (LOCAL_USER_ID,),
                )
                self._create_notification_settings_schema(conn)
                conn.execute("PRAGMA user_version = 6")
                version = 6
            if version < 7:
                self._create_media_flags_schema(conn)
                conn.execute(
                    """INSERT OR IGNORE INTO media_favorites
                       (user_id,media_type,media_id,created_at)
                       SELECT user_id,'gallery',filename,updated_at
                       FROM images WHERE favorite=1"""
                )
                conn.execute("PRAGMA user_version = 7")
                version = 7
            if version < 8:
                self._create_hidden_models_schema(conn)
                conn.execute("PRAGMA user_version = 8")
                version = 8
            if version < 9:
                self._migrate_generation_queue_schema(conn)
                conn.execute("PRAGMA user_version = 9")
            conn.execute(
                """UPDATE generation_runs SET status='interrupted',ended_at=?
                   WHERE status='running'""",
                (time.time(),),
            )
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """INSERT OR IGNORE INTO users
                       (id, username, is_local, created_at)
                       VALUES (?, 'Local user', 1, ?)""",
                    (LOCAL_USER_ID, _now()),
                )
                self._import_legacy_images(conn)
                conn.execute(
                    """INSERT OR IGNORE INTO media_favorites
                       (user_id,media_type,media_id,created_at)
                       SELECT user_id,'gallery',filename,updated_at
                       FROM images WHERE favorite=1"""
                )
                self._import_prompt_vault(conn)
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    @staticmethod
    def _create_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE users (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL,
                is_local INTEGER NOT NULL DEFAULT 0 CHECK (is_local IN (0, 1)),
                created_at INTEGER NOT NULL
            );
            CREATE UNIQUE INDEX users_one_local
                ON users(is_local) WHERE is_local = 1;

            CREATE TABLE images (
                filename TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id),
                model TEXT,
                prompt TEXT,
                negative_prompt TEXT,
                width INTEGER,
                height INTEGER,
                steps INTEGER,
                seed INTEGER,
                cfg REAL,
                seconds REAL,
                created TEXT,
                downloads INTEGER NOT NULL DEFAULT 0,
                source_use_count INTEGER NOT NULL DEFAULT 0,
                favorite INTEGER NOT NULL DEFAULT 0 CHECK (favorite IN (0, 1)),
                nsfw INTEGER NOT NULL DEFAULT 0 CHECK (nsfw IN (0, 1)),
                collection TEXT NOT NULL DEFAULT '',
                tags_json TEXT NOT NULL DEFAULT '[]',
                metadata_json TEXT NOT NULL DEFAULT '{}',
                legacy_sidecar_text TEXT,
                imported_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE INDEX images_user_created ON images(user_id, imported_at DESC);
            CREATE INDEX images_user_model ON images(user_id, model);
            CREATE INDEX images_user_favorite ON images(user_id, favorite);

            CREATE TABLE tags (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id),
                name TEXT NOT NULL,
                name_key TEXT NOT NULL,
                UNIQUE(user_id,name_key)
            );
            CREATE TABLE image_tags (
                image_filename TEXT NOT NULL REFERENCES images(filename) ON DELETE CASCADE,
                tag_id INTEGER NOT NULL REFERENCES tags(id),
                position INTEGER NOT NULL,
                PRIMARY KEY(image_filename,tag_id),
                UNIQUE(image_filename,position)
            );
            CREATE TABLE collections (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id),
                name TEXT NOT NULL,
                name_key TEXT NOT NULL,
                UNIQUE(user_id,name_key)
            );
            CREATE TABLE image_collections (
                image_filename TEXT PRIMARY KEY REFERENCES images(filename) ON DELETE CASCADE,
                collection_id INTEGER NOT NULL REFERENCES collections(id)
            );
            CREATE TABLE media_favorites (
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                media_type TEXT NOT NULL CHECK (media_type IN ('gallery','asset')),
                media_id TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                PRIMARY KEY(user_id,media_type,media_id)
            );
            CREATE INDEX media_favorites_media
                ON media_favorites(media_type,media_id);
            CREATE TABLE image_featured (
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                image_filename TEXT NOT NULL REFERENCES images(filename) ON DELETE CASCADE,
                created_at INTEGER NOT NULL,
                PRIMARY KEY(user_id,image_filename)
            );
            CREATE INDEX image_featured_user ON image_featured(user_id,image_filename);

            CREATE TABLE source_assets (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id),
                relative_path TEXT NOT NULL UNIQUE,
                original_name TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                byte_size INTEGER NOT NULL CHECK (byte_size >= 0),
                created_at INTEGER NOT NULL,
                deleted_at INTEGER,
                total_uses INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE image_sources (
                id INTEGER PRIMARY KEY,
                output_filename TEXT NOT NULL REFERENCES images(filename) ON DELETE CASCADE,
                source_type TEXT NOT NULL CHECK
                    (source_type IN ('gallery', 'uploaded', 'legacy')),
                source_filename TEXT,
                asset_id TEXT REFERENCES source_assets(id),
                display_name TEXT NOT NULL DEFAULT '',
                position INTEGER NOT NULL,
                UNIQUE(output_filename, position)
            );
            CREATE INDEX image_sources_output ON image_sources(output_filename, position);
            CREATE INDEX image_sources_gallery ON image_sources(source_filename);
            CREATE INDEX image_sources_asset ON image_sources(asset_id);
            CREATE TRIGGER image_sources_increment_asset_uses
            AFTER INSERT ON image_sources
            WHEN NEW.asset_id IS NOT NULL
            BEGIN
                UPDATE source_assets SET total_uses=total_uses+1 WHERE id=NEW.asset_id;
            END;
            CREATE TRIGGER image_sources_increment_gallery_uses
            AFTER INSERT ON image_sources
            WHEN NEW.source_filename IS NOT NULL
            BEGIN
                UPDATE images SET source_use_count=source_use_count+1
                WHERE filename=NEW.source_filename;
            END;

            CREATE TABLE prompt_ideas (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id),
                title TEXT NOT NULL,
                prompt TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                legacy_json TEXT
            );
            CREATE INDEX prompt_ideas_user_created
                ON prompt_ideas(user_id, created_at DESC);

            CREATE TABLE generation_runs (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id),
                output_filename TEXT UNIQUE,
                model TEXT NOT NULL,
                backend TEXT NOT NULL DEFAULT 'local',
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                steps INTEGER NOT NULL,
                cfg REAL,
                extra TEXT NOT NULL DEFAULT '',
                edit_mode INTEGER NOT NULL DEFAULT 0 CHECK (edit_mode IN (0, 1)),
                reference_count INTEGER NOT NULL DEFAULT 0,
                reference_bytes INTEGER NOT NULL DEFAULT 0,
                started_at REAL NOT NULL,
                ended_at REAL,
                duration_seconds REAL,
                status TEXT NOT NULL CHECK
                    (status IN ('queued','running','succeeded','failed','cancelled','interrupted')),
                payload_json TEXT NOT NULL DEFAULT '{}',
                queue_position INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX generation_runs_estimate
                ON generation_runs(user_id,model,backend,edit_mode,status);
            CREATE TABLE notification_settings (
                user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                telegram_enabled INTEGER NOT NULL DEFAULT 0 CHECK (telegram_enabled IN (0,1)),
                telegram_bot_token TEXT NOT NULL DEFAULT '',
                telegram_chat_id TEXT NOT NULL DEFAULT '',
                email_enabled INTEGER NOT NULL DEFAULT 0 CHECK (email_enabled IN (0,1)),
                smtp_host TEXT NOT NULL DEFAULT '',
                smtp_port INTEGER NOT NULL DEFAULT 587,
                smtp_security TEXT NOT NULL DEFAULT 'starttls'
                    CHECK (smtp_security IN ('starttls','ssl','none')),
                smtp_username TEXT NOT NULL DEFAULT '',
                smtp_password TEXT NOT NULL DEFAULT '',
                email_from TEXT NOT NULL DEFAULT '',
                email_to TEXT NOT NULL DEFAULT '',
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE hidden_models (
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                model_id TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                PRIMARY KEY(user_id,model_id)
            );
            """
        )

    @staticmethod
    def _create_media_flags_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS media_favorites (
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                media_type TEXT NOT NULL CHECK (media_type IN ('gallery','asset')),
                media_id TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                PRIMARY KEY(user_id,media_type,media_id)
            );
            CREATE INDEX IF NOT EXISTS media_favorites_media
                ON media_favorites(media_type,media_id);
            CREATE TABLE IF NOT EXISTS image_featured (
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                image_filename TEXT NOT NULL REFERENCES images(filename) ON DELETE CASCADE,
                created_at INTEGER NOT NULL,
                PRIMARY KEY(user_id,image_filename)
            );
            CREATE INDEX IF NOT EXISTS image_featured_user
                ON image_featured(user_id,image_filename);
            """
        )

    @staticmethod
    def _create_generation_runs_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS generation_runs (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id),
                output_filename TEXT UNIQUE,
                model TEXT NOT NULL,
                backend TEXT NOT NULL DEFAULT 'local',
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                steps INTEGER NOT NULL,
                cfg REAL,
                extra TEXT NOT NULL DEFAULT '',
                edit_mode INTEGER NOT NULL DEFAULT 0 CHECK (edit_mode IN (0, 1)),
                reference_count INTEGER NOT NULL DEFAULT 0,
                reference_bytes INTEGER NOT NULL DEFAULT 0,
                started_at REAL NOT NULL,
                ended_at REAL,
                duration_seconds REAL,
                status TEXT NOT NULL CHECK
                    (status IN ('queued','running','succeeded','failed','cancelled','interrupted')),
                payload_json TEXT NOT NULL DEFAULT '{}',
                queue_position INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS generation_runs_estimate
                ON generation_runs(user_id,model,backend,edit_mode,status);
            """
        )

    @staticmethod
    def _migrate_generation_queue_schema(conn: sqlite3.Connection) -> None:
        columns = (
            "id,user_id,output_filename,model,backend,width,height,steps,cfg,extra,"
            "edit_mode,reference_count,reference_bytes,started_at,ended_at,"
            "duration_seconds,status"
        )
        conn.executescript(
            """
            CREATE TABLE generation_runs_queue_new (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id),
                output_filename TEXT UNIQUE,
                model TEXT NOT NULL,
                backend TEXT NOT NULL DEFAULT 'local',
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                steps INTEGER NOT NULL,
                cfg REAL,
                extra TEXT NOT NULL DEFAULT '',
                edit_mode INTEGER NOT NULL DEFAULT 0 CHECK (edit_mode IN (0, 1)),
                reference_count INTEGER NOT NULL DEFAULT 0,
                reference_bytes INTEGER NOT NULL DEFAULT 0,
                started_at REAL NOT NULL,
                ended_at REAL,
                duration_seconds REAL,
                status TEXT NOT NULL CHECK
                    (status IN ('queued','running','succeeded','failed','cancelled','interrupted')),
                payload_json TEXT NOT NULL DEFAULT '{}',
                queue_position INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        conn.execute(
            "INSERT INTO generation_runs_queue_new (%s,payload_json,queue_position) "
            "SELECT %s,'{}',0 FROM generation_runs" % (columns, columns)
        )
        conn.execute("DROP TABLE generation_runs")
        conn.execute("ALTER TABLE generation_runs_queue_new RENAME TO generation_runs")
        conn.execute(
            "CREATE INDEX generation_runs_estimate "
            "ON generation_runs(user_id,model,backend,edit_mode,status)"
        )

    @staticmethod
    def _create_notification_settings_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS notification_settings (
                user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                telegram_enabled INTEGER NOT NULL DEFAULT 0 CHECK (telegram_enabled IN (0,1)),
                telegram_bot_token TEXT NOT NULL DEFAULT '',
                telegram_chat_id TEXT NOT NULL DEFAULT '',
                email_enabled INTEGER NOT NULL DEFAULT 0 CHECK (email_enabled IN (0,1)),
                smtp_host TEXT NOT NULL DEFAULT '',
                smtp_port INTEGER NOT NULL DEFAULT 587,
                smtp_security TEXT NOT NULL DEFAULT 'starttls'
                    CHECK (smtp_security IN ('starttls','ssl','none')),
                smtp_username TEXT NOT NULL DEFAULT '',
                smtp_password TEXT NOT NULL DEFAULT '',
                email_from TEXT NOT NULL DEFAULT '',
                email_to TEXT NOT NULL DEFAULT '',
                updated_at INTEGER NOT NULL
            );
            """
        )

    @staticmethod
    def _create_hidden_models_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS hidden_models (
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                model_id TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                PRIMARY KEY(user_id,model_id)
            );
            """
        )

    @classmethod
    def _backfill_generation_runs(cls, conn: sqlite3.Connection) -> None:
        rows = conn.execute(
            """SELECT filename,model,width,height,steps,cfg,seconds,created,metadata_json
               FROM images WHERE seconds IS NOT NULL AND seconds>0 AND model IS NOT NULL"""
        ).fetchall()
        for row in rows:
            try:
                meta = json.loads(row["metadata_json"] or "{}")
            except (TypeError, ValueError):
                meta = {}
            if not isinstance(meta, dict):
                meta = {}
            sources = conn.execute(
                "SELECT COUNT(*) FROM image_sources WHERE output_filename=?",
                (row["filename"],),
            ).fetchone()[0]
            try:
                started_at = time.mktime(time.strptime(
                    row["created"], "%Y-%m-%dT%H:%M:%S%z"
                )) - float(row["seconds"])
            except (TypeError, ValueError, OverflowError):
                started_at = float(row["seconds"] or 0)
            conn.execute(
                """INSERT OR IGNORE INTO generation_runs
                   (id,user_id,output_filename,model,backend,width,height,steps,cfg,extra,
                    edit_mode,reference_count,started_at,ended_at,duration_seconds,status)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    str(uuid.uuid4()), LOCAL_USER_ID, row["filename"], row["model"], "local",
                    row["width"] or 0, row["height"] or 0, row["steps"] or 0,
                    row["cfg"], str(meta.get("extra") or ""), int(sources > 0),
                    sources, started_at, started_at + float(row["seconds"]),
                    float(row["seconds"]), "succeeded",
                ),
            )

    @staticmethod
    def _create_asset_usage_trigger(conn: sqlite3.Connection) -> None:
        conn.execute(
            """CREATE TRIGGER IF NOT EXISTS image_sources_increment_asset_uses
               AFTER INSERT ON image_sources
               WHEN NEW.asset_id IS NOT NULL
               BEGIN
                   UPDATE source_assets SET total_uses=total_uses+1 WHERE id=NEW.asset_id;
               END"""
        )

    @staticmethod
    def _create_gallery_usage_trigger(conn: sqlite3.Connection) -> None:
        conn.execute(
            """CREATE TRIGGER IF NOT EXISTS image_sources_increment_gallery_uses
               AFTER INSERT ON image_sources
               WHEN NEW.source_filename IS NOT NULL
               BEGIN
                   UPDATE images SET source_use_count=source_use_count+1
                   WHERE filename=NEW.source_filename;
               END"""
        )

    @staticmethod
    def _image_values(filename: str, meta: dict[str, Any]) -> tuple:
        tags = meta.get("tags")
        if not isinstance(tags, list):
            tags = []
        tags = [tag for tag in tags if isinstance(tag, str)]
        try:
            downloads = max(0, int(meta.get("downloads", 0) or 0))
        except (TypeError, ValueError, OverflowError):
            downloads = 0
        return (
            filename, LOCAL_USER_ID, meta.get("model"), meta.get("prompt"),
            meta.get("neg"), meta.get("w"), meta.get("h"), meta.get("steps"),
            meta.get("seed"), meta.get("cfg"), meta.get("seconds"),
            meta.get("created"), downloads,
            int(meta.get("favorite") is True), int(meta.get("nsfw") is True),
            str(meta.get("collection") or ""), _dump(tags), _dump(meta), _now(), _now(),
        )

    def _insert_image(
        self, conn: sqlite3.Connection, filename: str, meta: dict[str, Any],
        legacy_sidecar_text: str | None = None,
    ) -> bool:
        values = self._image_values(filename, meta)
        cur = conn.execute(
            """INSERT OR IGNORE INTO images
               (filename,user_id,model,prompt,negative_prompt,width,height,steps,seed,
                cfg,seconds,created,downloads,favorite,nsfw,collection,tags_json,
                metadata_json,imported_at,updated_at,legacy_sidecar_text)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            values[:18] + (values[18], values[19], legacy_sidecar_text),
        )
        if cur.rowcount:
            self._sync_tags_and_collection(conn, filename, meta)
            self._import_image_sources(conn, filename, meta)
            return True
        return False

    @staticmethod
    def _sync_tags_and_collection(
        conn: sqlite3.Connection, filename: str, meta: dict[str, Any]
    ) -> None:
        tags = meta.get("tags")
        if not isinstance(tags, list):
            tags = []
        for position, tag in enumerate(tags):
            if not isinstance(tag, str) or not tag.strip():
                continue
            tag = tag.strip()
            key = tag.casefold()
            conn.execute(
                """INSERT OR IGNORE INTO tags(user_id,name,name_key) VALUES(?,?,?)""",
                (LOCAL_USER_ID, tag, key),
            )
            tag_row = conn.execute(
                "SELECT id FROM tags WHERE user_id=? AND name_key=?",
                (LOCAL_USER_ID, key),
            ).fetchone()
            conn.execute(
                """INSERT OR IGNORE INTO image_tags(image_filename,tag_id,position)
                   VALUES(?,?,?)""",
                (filename, tag_row["id"], position),
            )
        collection = meta.get("collection")
        if isinstance(collection, str) and collection.strip():
            name = collection.strip()
            key = name.casefold()
            conn.execute(
                """INSERT OR IGNORE INTO collections(user_id,name,name_key)
                   VALUES(?,?,?)""",
                (LOCAL_USER_ID, name, key),
            )
            collection_row = conn.execute(
                "SELECT id FROM collections WHERE user_id=? AND name_key=?",
                (LOCAL_USER_ID, key),
            ).fetchone()
            conn.execute(
                """INSERT OR IGNORE INTO image_collections(image_filename,collection_id)
                   VALUES(?,?)""",
                (filename, collection_row["id"]),
            )

    @staticmethod
    def _import_image_sources(
        conn: sqlite3.Connection, filename: str, meta: dict[str, Any]
    ) -> None:
        gallery = meta.get("source_images")
        names = meta.get("source_image_names")
        if not isinstance(gallery, list):
            gallery = []
        if not isinstance(names, list):
            names = []
        remaining_gallery = [name for name in gallery if isinstance(name, str) and name]
        entries: list[tuple[str, str | None, str]] = []
        for display_name in names:
            if not isinstance(display_name, str) or not display_name:
                continue
            if display_name in remaining_gallery:
                remaining_gallery.remove(display_name)
                entries.append(("gallery", display_name, display_name))
            else:
                # Older versions recorded a local filename but discarded its bytes.
                entries.append(("legacy", None, display_name))
        entries.extend(("gallery", name, name) for name in remaining_gallery)
        for position, (kind, source_filename, display_name) in enumerate(entries):
            conn.execute(
                """INSERT OR IGNORE INTO image_sources
                   (output_filename,source_type,source_filename,display_name,position)
                   VALUES (?,?,?,?,?)""",
                (filename, kind, source_filename, display_name, position),
            )

    def _import_legacy_images(self, conn: sqlite3.Connection) -> None:
        for image_path in sorted(self.outputs.glob("*.png")):
            if not image_path.is_file():
                continue
            sidecar = image_path.with_suffix(".json")
            meta: dict[str, Any] = {}
            raw = None
            if sidecar.is_file():
                try:
                    raw = sidecar.read_text(encoding="utf-8")
                    decoded = json.loads(raw)
                    if isinstance(decoded, dict):
                        meta = decoded
                except (OSError, UnicodeError, ValueError):
                    # Preserve even malformed legacy metadata verbatim in SQLite.
                    try:
                        raw = sidecar.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        raw = None
            self._insert_image(conn, image_path.name, meta, raw)

    def _import_prompt_vault(self, conn: sqlite3.Connection) -> None:
        if not self.prompt_vault.exists():
            return
        try:
            raw = self.prompt_vault.read_text(encoding="utf-8")
            items = json.loads(raw)
        except (OSError, UnicodeError, ValueError) as exc:
            raise RuntimeError(f"Could not safely import prompt vault: {exc}") from exc
        if not isinstance(items, list):
            raise RuntimeError("Could not safely import prompt vault: expected a JSON list")
        for item in items:
            if not isinstance(item, dict):
                continue
            item_id = item.get("id")
            title = item.get("title")
            prompt = item.get("prompt")
            created_at = item.get("created_at")
            if not all(isinstance(v, str) and v for v in (item_id, title, prompt)):
                continue
            try:
                created_at = int(created_at)
            except (TypeError, ValueError):
                created_at = _now()
            conn.execute(
                """INSERT OR IGNORE INTO prompt_ideas
                   (id,user_id,title,prompt,created_at,legacy_json)
                   VALUES (?,?,?,?,?,?)""",
                (item_id, LOCAL_USER_ID, title, prompt, created_at, _dump(item)),
            )

    def reconcile_files(self) -> None:
        """Import newly-created/external PNGs without overwriting DB-owned data."""
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._import_legacy_images(conn)
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    @staticmethod
    def _metadata_from_row(row: sqlite3.Row) -> dict[str, Any]:
        try:
            meta = json.loads(row["metadata_json"])
        except (TypeError, ValueError):
            meta = {}
        if not isinstance(meta, dict):
            meta = {}
        meta.update({
            "model": row["model"], "prompt": row["prompt"],
            "neg": row["negative_prompt"], "w": row["width"], "h": row["height"],
            "steps": row["steps"], "seed": row["seed"], "cfg": row["cfg"],
            "seconds": row["seconds"], "created": row["created"],
            "downloads": row["downloads"], "favorite": bool(row["favorite"]),
            "nsfw": bool(row["nsfw"]), "collection": row["collection"],
        })
        try:
            meta["tags"] = json.loads(row["tags_json"])
        except (TypeError, ValueError):
            meta["tags"] = []
        return meta

    def gallery(self, user_id: str = LOCAL_USER_ID) -> list[dict[str, Any]]:
        self.reconcile_files()
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT i.*,
                          EXISTS(SELECT 1 FROM media_favorites f
                                 WHERE f.user_id=? AND f.media_type='gallery'
                                   AND f.media_id=i.filename) AS viewer_favorite,
                          (SELECT COUNT(*) FROM media_favorites f
                           WHERE f.media_type='gallery' AND f.media_id=i.filename)
                              AS favorite_count,
                          EXISTS(SELECT 1 FROM image_featured x
                                 WHERE x.user_id=? AND x.image_filename=i.filename)
                              AS viewer_featured,
                          (SELECT COUNT(*) FROM image_featured x
                           WHERE x.image_filename=i.filename) AS like_count
                   FROM images i WHERE i.user_id = ? ORDER BY i.imported_at DESC""",
                (user_id, user_id, user_id),
            ).fetchall()
            # The filesystem is authoritative for whether the generated media exists.
            rows = [row for row in rows if (self.outputs / row["filename"]).is_file()]
            items = []
            for row in rows:
                meta = self._metadata_from_row(row)
                meta["favorite"] = bool(row["viewer_favorite"])
                meta["favorite_count"] = int(row["favorite_count"] or 0)
                meta["featured"] = bool(row["viewer_featured"])
                meta["like_count"] = row["like_count"]
                meta["source_use_count"] = row["source_use_count"]
                sources = conn.execute(
                     """SELECT s.*, a.original_name, a.relative_path, a.deleted_at
                       FROM image_sources s LEFT JOIN source_assets a ON a.id=s.asset_id
                       WHERE s.output_filename=? ORDER BY s.position""",
                    (row["filename"],),
                ).fetchall()
                gallery_sources = []
                source_names = []
                source_assets = []
                source_references = []
                for source in sources:
                    if source["source_type"] == "gallery" and source["source_filename"]:
                        gallery_sources.append(source["source_filename"])
                        source_references.append({
                            "type": "gallery", "filename": source["source_filename"],
                            "name": source["display_name"] or source["source_filename"],
                        })
                    if source["source_type"] == "legacy":
                        source_names.append(source["display_name"])
                        source_references.append({
                            "type": "legacy", "name": source["display_name"],
                        })
                    elif source["source_type"] == "uploaded":
                        source_names.append(source["display_name"] or source["original_name"] or "")
                        source_assets.append({
                            "id": source["asset_id"],
                            "name": source["original_name"] or source["display_name"],
                        })
                        source_references.append({
                            "type": "uploaded", "id": source["asset_id"],
                            "name": source["original_name"] or source["display_name"],
                            "deleted": source["deleted_at"] is not None,
                        })
                if gallery_sources:
                    meta["source_images"] = gallery_sources
                if source_names:
                    meta["source_image_names"] = source_names
                if source_assets:
                    meta["source_assets"] = source_assets
                if source_references:
                    meta["source_references"] = source_references
                items.append({"name": row["filename"], "meta": meta})
            return items

    def get_image(self, filename: str) -> tuple[dict[str, Any] | None, str | None]:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM images WHERE filename=? AND user_id=?",
                (filename, LOCAL_USER_ID),
            ).fetchone()
            if row is None:
                return None, None
            return self._metadata_from_row(row), row["legacy_sidecar_text"]

    def update_image(self, filename: str, updates: dict[str, Any]) -> dict[str, Any] | None:
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM images WHERE filename=? AND user_id=?",
                (filename, LOCAL_USER_ID),
            ).fetchone()
            if row is None:
                conn.rollback()
                return None
            meta = self._metadata_from_row(row)
            meta.update(updates)
            values = self._image_values(filename, meta)
            conn.execute(
                """UPDATE images SET model=?,prompt=?,negative_prompt=?,width=?,height=?,
                   steps=?,seed=?,cfg=?,seconds=?,created=?,downloads=?,favorite=?,nsfw=?,
                   collection=?,tags_json=?,metadata_json=?,updated_at=?
                   WHERE filename=? AND user_id=?""",
                (values[2], values[3], values[4], values[5], values[6], values[7],
                 values[8], values[9], values[10], values[11], values[12], values[13],
                 values[14], values[15], values[16], values[17], _now(),
                 filename, LOCAL_USER_ID),
            )
            conn.execute("DELETE FROM image_tags WHERE image_filename=?", (filename,))
            conn.execute("DELETE FROM image_collections WHERE image_filename=?", (filename,))
            self._sync_tags_and_collection(conn, filename, meta)
            if "favorite" in updates:
                if updates["favorite"] is True:
                    conn.execute(
                        """INSERT OR IGNORE INTO media_favorites
                           (user_id,media_type,media_id,created_at)
                           VALUES(?,?,?,?)""",
                        (LOCAL_USER_ID, "gallery", filename, _now()),
                    )
                else:
                    conn.execute(
                        """DELETE FROM media_favorites
                           WHERE user_id=? AND media_type='gallery' AND media_id=?""",
                        (LOCAL_USER_ID, filename),
                    )
            conn.commit()
            return meta

    def increment_download(self, filename: str) -> tuple[dict[str, Any] | None, int | None]:
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM images WHERE filename=? AND user_id=?",
                (filename, LOCAL_USER_ID),
            ).fetchone()
            if row is None:
                conn.rollback()
                return None, None
            meta = self._metadata_from_row(row)
            if meta.get("nsfw") is True:
                # Caller enforces session authorization before incrementing.
                pass
            count = max(0, int(meta.get("downloads", 0) or 0)) + 1
            meta["downloads"] = count
            values = self._image_values(filename, meta)
            conn.execute(
                """UPDATE images SET downloads=?,metadata_json=?,updated_at=?
                   WHERE filename=? AND user_id=?""",
                (count, values[17], _now(), filename, LOCAL_USER_ID),
            )
            conn.commit()
            return meta, count

    def is_nsfw(self, filename: str) -> bool:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT nsfw FROM images WHERE filename=? AND user_id=?",
                (filename, LOCAL_USER_ID),
            ).fetchone()
            return bool(row["nsfw"]) if row else False

    def delete_image_record(self, filename: str) -> None:
        """Remove the catalog row; source files are intentionally never collected."""
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "DELETE FROM media_favorites WHERE media_type='gallery' AND media_id=?",
                (filename,),
            )
            conn.execute(
                "DELETE FROM images WHERE filename=? AND user_id=?",
                (filename, LOCAL_USER_ID),
            )
            conn.commit()

    def set_media_favorite(
        self, media_type: str, media_id: str, user_id: str, favorite: bool
    ) -> tuple[bool, int] | None:
        if media_type not in ("gallery", "asset") or not isinstance(media_id, str) or not media_id:
            return None
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if media_type == "gallery":
                exists = conn.execute(
                    "SELECT 1 FROM images WHERE filename=?", (media_id,)
                ).fetchone()
            else:
                exists = conn.execute(
                    "SELECT 1 FROM source_assets WHERE id=? AND deleted_at IS NULL",
                    (media_id,),
                ).fetchone()
            if exists is None:
                conn.rollback()
                return None
            if favorite:
                conn.execute(
                    """INSERT OR IGNORE INTO media_favorites
                       (user_id,media_type,media_id,created_at) VALUES(?,?,?,?)""",
                    (user_id, media_type, media_id, _now()),
                )
            else:
                conn.execute(
                    """DELETE FROM media_favorites
                       WHERE user_id=? AND media_type=? AND media_id=?""",
                    (user_id, media_type, media_id),
                )
            count = int(conn.execute(
                """SELECT COUNT(*) FROM media_favorites
                   WHERE media_type=? AND media_id=?""",
                (media_type, media_id),
            ).fetchone()[0])
            if media_type == "gallery" and user_id == LOCAL_USER_ID:
                conn.execute(
                    "UPDATE images SET favorite=?,updated_at=? WHERE filename=?",
                    (int(favorite), _now(), media_id),
                )
            conn.commit()
            return favorite, count

    def set_image_featured(
        self, filename: str, user_id: str, featured: bool
    ) -> tuple[bool, int] | None:
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            exists = conn.execute(
                "SELECT 1 FROM images WHERE filename=?", (filename,)
            ).fetchone()
            if exists is None:
                conn.rollback()
                return None
            if featured:
                conn.execute(
                    """INSERT OR IGNORE INTO image_featured
                       (user_id,image_filename,created_at) VALUES(?,?,?)""",
                    (user_id, filename, _now()),
                )
            else:
                conn.execute(
                    "DELETE FROM image_featured WHERE user_id=? AND image_filename=?",
                    (user_id, filename),
                )
            count = conn.execute(
                "SELECT COUNT(*) FROM image_featured WHERE image_filename=?", (filename,)
            ).fetchone()[0]
            conn.commit()
            return featured, count

    def save_prompt_idea(self, item: dict[str, Any]) -> bool:
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            count = conn.execute(
                "SELECT count(*) FROM prompt_ideas WHERE user_id=?",
                (LOCAL_USER_ID,),
            ).fetchone()[0]
            if count >= 500:
                conn.rollback()
                return False
            conn.execute(
                """INSERT INTO prompt_ideas(id,user_id,title,prompt,created_at)
                   VALUES(?,?,?,?,?)""",
                (item["id"], LOCAL_USER_ID, item["title"], item["prompt"], item["created_at"]),
            )
            conn.commit()
            return True

    def prompt_ideas(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT id,title,prompt,created_at FROM prompt_ideas
                   WHERE user_id=? ORDER BY created_at DESC,id""",
                (LOCAL_USER_ID,),
            ).fetchall()
            return [dict(row) for row in rows]

    def delete_prompt_idea(self, item_id: str) -> bool:
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                "DELETE FROM prompt_ideas WHERE id=? AND user_id=?",
                (item_id, LOCAL_USER_ID),
            )
            conn.commit()
            return cur.rowcount > 0

    def register_generated_image(
        self, filename: str, metadata: dict[str, Any],
        input_paths: list[str] | None = None,
        source_images: list[str | None] | None = None,
        source_names: list[str] | None = None,
        source_asset_ids: list[str | None] | None = None,
    ) -> None:
        """Persist a successful generation and keep uploaded source bytes."""
        input_paths = input_paths or []
        source_images = source_images or []
        source_names = source_names or []
        source_asset_ids = source_asset_ids or []
        source_rows: list[dict[str, Any]] = []
        source_dir = self.outputs / ".sources"
        for index, temp_name in enumerate(input_paths):
            gallery_name = source_images[index] if index < len(source_images) else None
            display_name = source_names[index] if index < len(source_names) else ""
            existing_asset_id = (
                source_asset_ids[index] if index < len(source_asset_ids) else None
            )
            if gallery_name:
                source_rows.append({
                    "type": "gallery", "source_filename": gallery_name,
                    "display_name": display_name or gallery_name, "position": index,
                })
                continue
            if existing_asset_id:
                asset = self.source_asset(existing_asset_id)
                if asset:
                    source_rows.append({
                        "type": "uploaded", "asset_id": existing_asset_id,
                        "display_name": display_name or asset[2], "position": index,
                    })
                    continue
            source_path = Path(temp_name)
            if not source_path.is_file():
                continue
            original_name = Path(display_name).name or f"reference-{index + 1}{source_path.suffix}"
            asset_id = uuid.uuid4().hex
            relative = f".sources/{asset_id}{source_path.suffix.lower()}"
            target = self.outputs / relative
            source_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, target)
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            mime = mimetypes.guess_type(original_name)[0] or "application/octet-stream"
            source_rows.append({
                "type": "uploaded", "asset_id": asset_id, "relative_path": relative,
                "original_name": original_name, "mime_type": mime, "sha256": digest,
                "byte_size": target.stat().st_size, "display_name": original_name,
                "position": index,
            })
        stored_metadata = {key: value for key, value in metadata.items()
                           if not key.startswith("_")}
        stored_metadata.pop("source_images", None)
        stored_metadata.pop("source_image_names", None)
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._insert_image(conn, filename, stored_metadata)
            for source in source_rows:
                if source["type"] == "uploaded":
                    if "relative_path" in source:
                        conn.execute(
                            """INSERT OR IGNORE INTO source_assets
                               (id,user_id,relative_path,original_name,mime_type,sha256,byte_size,created_at)
                               VALUES(?,?,?,?,?,?,?,?)""",
                            (source["asset_id"], LOCAL_USER_ID, source["relative_path"],
                             source["original_name"], source["mime_type"], source["sha256"],
                             source["byte_size"], _now()),
                        )
                    conn.execute(
                        """INSERT OR IGNORE INTO image_sources
                           (output_filename,source_type,asset_id,display_name,position)
                           VALUES(?,?,?,?,?)""",
                        (filename, "uploaded", source["asset_id"], source["display_name"],
                         source["position"]),
                    )
                else:
                    conn.execute(
                        """INSERT OR IGNORE INTO image_sources
                           (output_filename,source_type,source_filename,display_name,position)
                           VALUES(?,?,?,?,?)""",
                        (filename, "gallery", source["source_filename"],
                         source["display_name"], source["position"]),
                    )
            conn.commit()

    def source_asset(
        self, asset_id: str, user_id: str = LOCAL_USER_ID
    ) -> tuple[Path, str, str] | None:
        with self.connection() as conn:
            row = conn.execute(
                """SELECT a.relative_path,a.mime_type,a.original_name
                   FROM source_assets a WHERE a.id=? AND a.user_id=?
                     AND a.deleted_at IS NULL""",
                (asset_id, user_id),
            ).fetchone()
            if row is None:
                return None
            path = (self.outputs / row["relative_path"]).resolve()
            try:
                path.relative_to((self.outputs / ".sources").resolve())
            except ValueError:
                return None
            if not path.is_file():
                return None
            return path, row["mime_type"], row["original_name"]

    def create_source_asset(
        self, original_name: str, mime_type: str, content: bytes,
    ) -> dict[str, Any]:
        """Persist a user-uploaded reference independently of any generation."""
        suffix = Path(original_name).suffix.lower()
        allowed = {".png": "image/png", ".jpg": "image/jpeg",
                   ".jpeg": "image/jpeg", ".webp": "image/webp"}
        if suffix not in allowed or allowed[suffix] != mime_type:
            raise ValueError("Choose a PNG, JPEG, or WebP image")
        if len(content) == 0 or len(content) > 20 * 1024 * 1024:
            raise ValueError("Image must be non-empty and no larger than 20 MB")
        if not content.startswith({
            "image/png": b"\x89PNG\r\n\x1a\n",
            "image/jpeg": b"\xff\xd8\xff",
            "image/webp": b"RIFF",
        }[mime_type]):
            raise ValueError("Image data does not match its file type")
        if mime_type == "image/webp" and content[8:12] != b"WEBP":
            raise ValueError("Image data does not match its file type")
        asset_id = uuid.uuid4().hex
        relative = f".sources/{asset_id}{suffix if suffix != '.jpeg' else '.jpg'}"
        target = self.outputs / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        try:
            temporary.write_bytes(content)
            os.replace(temporary, target)
            with self.connection() as conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """INSERT INTO source_assets
                       (id,user_id,relative_path,original_name,mime_type,sha256,byte_size,created_at)
                       VALUES(?,?,?,?,?,?,?,?)""",
                    (asset_id, LOCAL_USER_ID, relative, Path(original_name).name[:240],
                     mime_type, hashlib.sha256(content).hexdigest(), len(content), _now()),
                )
                conn.commit()
        except Exception:
            temporary.unlink(missing_ok=True)
            target.unlink(missing_ok=True)
            raise
        return {
            "id": asset_id, "name": Path(original_name).name[:240],
            "mime_type": mime_type, "byte_size": len(content), "created_at": _now(),
            "available": True, "url": f"/source-assets/{asset_id}",
            "thumbnail_url": f"/source-thumbnails/{asset_id}",
        }

    def source_assets(self, user_id: str = LOCAL_USER_ID) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT a.id,a.original_name,a.mime_type,a.byte_size,a.created_at,
                           a.relative_path,
                           a.total_uses AS use_count,
                           EXISTS(SELECT 1 FROM media_favorites f
                                  WHERE f.user_id=? AND f.media_type='asset'
                                    AND f.media_id=a.id) AS viewer_favorite,
                           (SELECT COUNT(*) FROM media_favorites f
                            WHERE f.media_type='asset' AND f.media_id=a.id)
                              AS favorite_count
                   FROM source_assets a WHERE a.user_id=? AND a.deleted_at IS NULL
                   ORDER BY a.created_at DESC,a.id""",
                (user_id, user_id),
            ).fetchall()
        return [{
            "id": row["id"], "name": row["original_name"],
            "mime_type": row["mime_type"], "byte_size": row["byte_size"],
            "created_at": row["created_at"], "use_count": row["use_count"],
            "favorite": bool(row["viewer_favorite"]),
            "favorite_count": int(row["favorite_count"] or 0),
            "available": (self.outputs / row["relative_path"]).is_file(),
            "url": f"/source-assets/{row['id']}",
            "thumbnail_url": f"/source-thumbnails/{row['id']}",
        } for row in rows]

    def source_asset_info(
        self, asset_id: str, user_id: str = LOCAL_USER_ID
    ) -> dict[str, Any] | None:
        asset = next(
            (item for item in self.source_assets(user_id) if item["id"] == asset_id),
            None,
        )
        return asset

    def delete_source_asset(self, asset_id: str) -> dict[str, Any] | None:
        """Remove asset bytes while retaining a tombstone for source provenance."""
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """SELECT id,relative_path,original_name FROM source_assets
                   WHERE id=? AND user_id=? AND deleted_at IS NULL""",
                (asset_id, LOCAL_USER_ID),
            ).fetchone()
            if row is None:
                conn.rollback()
                return None
            use_count = conn.execute(
                "SELECT total_uses FROM source_assets WHERE id=?",
                (asset_id,),
            ).fetchone()[0]
            conn.execute(
                "UPDATE source_assets SET deleted_at=? WHERE id=? AND user_id=?",
                (_now(), asset_id, LOCAL_USER_ID),
            )
            conn.execute(
                "DELETE FROM media_favorites WHERE media_type='asset' AND media_id=?",
                (asset_id,),
            )
            conn.commit()
        path = (self.outputs / row["relative_path"]).resolve()
        try:
            path.relative_to((self.outputs / ".sources").resolve())
            path.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass
        thumbnail = self.outputs / ".thumbnails" / "sources" / (asset_id + ".jpg")
        try:
            thumbnail.unlink(missing_ok=True)
        except OSError:
            pass
        return {"id": asset_id, "name": row["original_name"], "use_count": use_count}

    def start_generation_run(
        self, config: dict[str, Any], user_id: str = LOCAL_USER_ID
    ) -> str:
        run_id = str(uuid.uuid4())
        with self.connection() as conn:
            conn.execute(
                """INSERT INTO generation_runs
                   (id,user_id,model,backend,width,height,steps,cfg,extra,edit_mode,
                    reference_count,reference_bytes,started_at,status)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?, 'running')""",
                (
                    run_id, user_id, config["model"], config.get("backend", "local"),
                    config["width"], config["height"], config["steps"], config.get("cfg"),
                    config.get("extra", ""), int(bool(config.get("edit_mode"))),
                    config.get("reference_count", 0), config.get("reference_bytes", 0),
                    time.time(),
                ),
            )
        return run_id

    def finish_generation_run(
        self, run_id: str, status: str, duration_seconds: float,
        output_filename: str | None = None,
    ) -> None:
        if status not in {"succeeded", "failed", "cancelled"}:
            status = "failed"
        with self.connection() as conn:
            if status == "failed":
                # Keep the payload and reference files so a failed generation
                # stays in the queue list and can be retried. Succeeded and
                # user-cancelled generations leave the list.
                conn.execute(
                    """UPDATE generation_runs SET status=?,ended_at=?,duration_seconds=?,
                       output_filename=?,queue_position=0 WHERE id=?""",
                    (status, time.time(), max(0.0, float(duration_seconds)),
                     output_filename, run_id),
                )
            else:
                conn.execute(
                    """UPDATE generation_runs SET status=?,ended_at=?,duration_seconds=?,
                       output_filename=?,payload_json='{}',queue_position=0 WHERE id=?""",
                    (status, time.time(), max(0.0, float(duration_seconds)),
                     output_filename, run_id),
                )

    def enqueue_generation_run(
        self, config: dict[str, Any], user_id: str, payload: dict[str, Any], run_id: str
    ) -> int:
        with self.connection() as conn:
            conn.execute(
                """INSERT INTO generation_runs
                   (id,user_id,model,backend,width,height,steps,cfg,extra,edit_mode,
                    reference_count,reference_bytes,started_at,status,payload_json,
                    queue_position)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,'queued',?,
                    (SELECT COALESCE(MAX(queue_position),0)+1 FROM generation_runs
                     WHERE status='queued'))""",
                (
                    run_id, user_id, config["model"], config.get("backend", "local"),
                    config["width"], config["height"], config["steps"], config.get("cfg"),
                    config.get("extra", ""), int(bool(config.get("edit_mode"))),
                    config.get("reference_count", 0), config.get("reference_bytes", 0),
                    time.time(), _dump(payload),
                ),
            )
            row = conn.execute(
                "SELECT queue_position FROM generation_runs WHERE id=?", (run_id,)
            ).fetchone()
        return int(row["queue_position"])

    def queued_runs(self, user_id: str = LOCAL_USER_ID) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT id,payload_json FROM generation_runs
                   WHERE user_id=? AND status='queued'
                   ORDER BY queue_position ASC,started_at ASC""",
                (user_id,),
            ).fetchall()
        queued = []
        for row in rows:
            try:
                payload = json.loads(row["payload_json"] or "{}")
            except (TypeError, ValueError):
                payload = {}
            queued.append({"run_id": row["id"], "payload": payload})
        return queued

    def next_queued_run(self) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                """SELECT id,payload_json FROM generation_runs
                   WHERE status='queued'
                   ORDER BY queue_position ASC,started_at ASC LIMIT 1"""
            ).fetchone()
        if row is None:
            return None
        try:
            payload = json.loads(row["payload_json"] or "{}")
        except (TypeError, ValueError):
            payload = {}
        return {"run_id": row["id"], "payload": payload}

    def mark_generation_running(self, run_id: str) -> bool:
        with self.connection() as conn:
            cursor = conn.execute(
                """UPDATE generation_runs SET status='running',started_at=?,
                   queue_position=0 WHERE id=? AND status='queued'""",
                (time.time(), run_id),
            )
            updated = cursor.rowcount == 1
        return updated

    def cancel_queued_run(self, run_id: str, user_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT payload_json FROM generation_runs "
                "WHERE id=? AND user_id=? AND status='queued'",
                (run_id, user_id),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                """UPDATE generation_runs SET status='cancelled',ended_at=?,
                   duration_seconds=0,queue_position=0
                   WHERE id=? AND status='queued'""",
                (time.time(), run_id),
            )
            try:
                return json.loads(row["payload_json"] or "{}")
            except (TypeError, ValueError):
                return {}

    def reorder_queued_runs(self, user_id: str, run_ids: list[str]) -> bool:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT id FROM generation_runs WHERE user_id=? AND status='queued'",
                (user_id,),
            ).fetchall()
            current = [row["id"] for row in rows]
            if len(run_ids) != len(current) or set(run_ids) != set(current):
                return False
            conn.execute("BEGIN IMMEDIATE")
            try:
                for position, run_id in enumerate(run_ids, start=1):
                    conn.execute(
                        "UPDATE generation_runs SET queue_position=? WHERE id=?",
                        (position, run_id),
                    )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        return True

    def queue_items(self, user_id: str = LOCAL_USER_ID) -> list[dict[str, Any]]:
        """Queued items first (in queue order), then retained failed/cancelled ones."""
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT id,status,payload_json FROM generation_runs
                   WHERE user_id=? AND status IN ('queued','failed','cancelled')
                   AND payload_json<>'{}'
                   ORDER BY CASE WHEN status='queued' THEN 0 ELSE 1 END,
                            queue_position ASC,started_at ASC,ended_at ASC""",
                (user_id,),
            ).fetchall()
        items = []
        for row in rows:
            try:
                payload = json.loads(row["payload_json"] or "{}")
            except (TypeError, ValueError):
                payload = {}
            items.append({"run_id": row["id"], "state": row["status"], "payload": payload})
        return items

    def generation_run_record(
        self, run_id: str, user_id: str
    ) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT status,payload_json,output_filename,model,width,height,"
                "ended_at,duration_seconds FROM generation_runs WHERE id=? AND user_id=?",
                (run_id, user_id),
            ).fetchone()
        if row is None:
            return None
        try:
            payload = json.loads(row["payload_json"] or "{}")
        except (TypeError, ValueError):
            payload = {}
        return {
            "state": row["status"], "payload": payload,
            "output_filename": row["output_filename"], "model": row["model"],
            "w": row["width"], "h": row["height"],
            "ended_at": row["ended_at"], "duration_seconds": row["duration_seconds"],
        }

    def retry_generation_run(self, run_id: str, user_id: str) -> bool:
        with self.connection() as conn:
            cursor = conn.execute(
                """UPDATE generation_runs
                   SET status='queued',
                       queue_position=(SELECT COALESCE(MAX(queue_position),0)+1
                                       FROM generation_runs WHERE status='queued'),
                       started_at=?,ended_at=NULL,duration_seconds=NULL,
                       output_filename=NULL
                   WHERE id=? AND user_id=? AND status IN ('failed','cancelled')""",
                (time.time(), run_id, user_id),
            )
            updated = cursor.rowcount == 1
        return updated

    def dismiss_retained_run(
        self, run_id: str, user_id: str
    ) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT payload_json FROM generation_runs "
                "WHERE id=? AND user_id=? AND status IN ('failed','cancelled')",
                (run_id, user_id),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "DELETE FROM generation_runs WHERE id=? AND user_id=? "
                "AND status IN ('failed','cancelled')",
                (run_id, user_id),
            )
            try:
                return json.loads(row["payload_json"] or "{}")
            except (TypeError, ValueError):
                return {}

    def failed_generations(
        self, user_id: str = LOCAL_USER_ID, limit: int = 100
    ) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT id,model,width,height,steps,ended_at,duration_seconds,payload_json
                   FROM generation_runs
                   WHERE user_id=? AND status='failed'
                   ORDER BY ended_at DESC,started_at DESC LIMIT ?""",
                (user_id, max(1, min(100, int(limit)))),
            ).fetchall()
        failed = []
        for row in rows:
            try:
                payload = json.loads(row["payload_json"] or "{}")
            except (TypeError, ValueError):
                payload = {}
            snapshot = payload.get("snapshot") or {}
            meta = payload.get("meta") or {}
            failed.append({
                "run_id": row["id"], "model": row["model"],
                "w": row["width"], "h": row["height"], "steps": row["steps"],
                "ended_at": row["ended_at"],
                "duration_seconds": row["duration_seconds"],
                "has_payload": bool(payload.get("cmd")),
                "snapshot": snapshot,
                "source_images": meta.get("source_images") or [],
            })
        return failed

    def model_usage_statistics(self) -> dict[str, dict[str, Any]]:
        """Aggregate usage across every user recorded in this shared database."""
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT model,COUNT(*) AS total_uses,
                          SUM(CASE WHEN status='succeeded' THEN 1 ELSE 0 END) AS successful_uses,
                          AVG(CASE WHEN status='succeeded' THEN duration_seconds END)
                              AS average_seconds
                   FROM generation_runs
                   GROUP BY model"""
            ).fetchall()
        return {
            row["model"]: {
                "total_uses": int(row["total_uses"] or 0),
                "successful_uses": int(row["successful_uses"] or 0),
                "average_seconds": (
                    round(float(row["average_seconds"]), 1)
                    if row["average_seconds"] is not None else None
                ),
            }
            for row in rows
        }

    def estimate_generation(
        self, config: dict[str, Any], user_id: str = LOCAL_USER_ID
    ) -> dict[str, Any]:
        """Estimate from exact configuration samples, then model/operation history."""
        with self.connection() as conn:
            exact = conn.execute(
                """SELECT COUNT(*) AS samples,AVG(duration_seconds) AS seconds
                   FROM generation_runs
                   WHERE user_id=? AND status='succeeded' AND model=? AND backend=?
                     AND width=? AND height=? AND steps=? AND cfg IS ? AND extra=?
                     AND edit_mode=? AND reference_count=?""",
                (
                    user_id, config["model"], config.get("backend", "local"),
                    config["width"], config["height"], config["steps"], config.get("cfg"),
                    config.get("extra", ""), int(bool(config.get("edit_mode"))),
                    config.get("reference_count", 0),
                ),
            ).fetchone()
            model_average = conn.execute(
                """SELECT COUNT(*) AS samples,AVG(duration_seconds) AS seconds
                   FROM generation_runs
                   WHERE user_id=? AND status='succeeded' AND model=? AND backend=? AND edit_mode=?""",
                (
                    user_id, config["model"], config.get("backend", "local"),
                    int(bool(config.get("edit_mode"))),
                ),
            ).fetchone()
        exact_count = int(exact["samples"] or 0)
        broader_count = int(model_average["samples"] or 0)
        if exact_count >= 3:
            selected, scope = exact, "configuration"
        elif broader_count >= 3:
            selected, scope = model_average, "model"
        elif exact_count:
            selected, scope = exact, "configuration"
        elif broader_count:
            selected, scope = model_average, "model"
        else:
            selected, scope = None, None
        return {
            "available": selected is not None,
            "seconds": round(float(selected["seconds"]), 1) if selected else None,
            "sample_count": int(selected["samples"]) if selected else 0,
            "scope": scope,
            "exact_sample_count": exact_count,
        }

    def notification_settings(self, user_id: str = LOCAL_USER_ID) -> dict[str, Any]:
        defaults: dict[str, Any] = {
            "user_id": user_id, "telegram_enabled": False,
            "telegram_bot_token": "", "telegram_chat_id": "",
            "email_enabled": False, "smtp_host": "", "smtp_port": 587,
            "smtp_security": "starttls", "smtp_username": "",
            "smtp_password": "", "email_from": "", "email_to": "",
        }
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM notification_settings WHERE user_id=?", (user_id,)
            ).fetchone()
        if row is not None:
            defaults.update(dict(row))
            defaults["telegram_enabled"] = bool(defaults["telegram_enabled"])
            defaults["email_enabled"] = bool(defaults["email_enabled"])
        return defaults

    def save_notification_settings(
        self, user_id: str, values: dict[str, Any]
    ) -> dict[str, Any]:
        current = self.notification_settings(user_id)
        row = {
            "telegram_enabled": int(bool(values.get("telegram_enabled"))),
            "telegram_bot_token": (
                "" if values.get("clear_telegram_token") else
                values.get("telegram_bot_token") or current["telegram_bot_token"]
            ),
            "telegram_chat_id": str(values.get("telegram_chat_id") or ""),
            "email_enabled": int(bool(values.get("email_enabled"))),
            "smtp_host": str(values.get("smtp_host") or "").strip(),
            "smtp_port": int(values.get("smtp_port") or 587),
            "smtp_security": str(values.get("smtp_security") or "starttls"),
            "smtp_username": str(values.get("smtp_username") or "").strip(),
            "smtp_password": (
                "" if values.get("clear_smtp_password") else
                values.get("smtp_password") or current["smtp_password"]
            ),
            "email_from": str(values.get("email_from") or "").strip(),
            "email_to": str(values.get("email_to") or "").strip(),
        }
        with self.connection() as conn:
            conn.execute(
                """INSERT INTO notification_settings
                   (user_id,telegram_enabled,telegram_bot_token,telegram_chat_id,
                    email_enabled,smtp_host,smtp_port,smtp_security,smtp_username,
                    smtp_password,email_from,email_to,updated_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(user_id) DO UPDATE SET
                    telegram_enabled=excluded.telegram_enabled,
                    telegram_bot_token=excluded.telegram_bot_token,
                    telegram_chat_id=excluded.telegram_chat_id,
                    email_enabled=excluded.email_enabled,
                    smtp_host=excluded.smtp_host,smtp_port=excluded.smtp_port,
                    smtp_security=excluded.smtp_security,smtp_username=excluded.smtp_username,
                    smtp_password=excluded.smtp_password,email_from=excluded.email_from,
                    email_to=excluded.email_to,updated_at=excluded.updated_at""",
                (
                    user_id, row["telegram_enabled"], row["telegram_bot_token"],
                    row["telegram_chat_id"], row["email_enabled"], row["smtp_host"],
                    row["smtp_port"], row["smtp_security"], row["smtp_username"],
                    row["smtp_password"], row["email_from"], row["email_to"], _now(),
                ),
            )
        return self.notification_settings(user_id)

    def hidden_model_ids(self, user_id: str = LOCAL_USER_ID) -> list[str]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT model_id FROM hidden_models WHERE user_id=? ORDER BY model_id",
                (user_id,),
            ).fetchall()
        return [row["model_id"] for row in rows]

    def set_model_visible(
        self, user_id: str, model_id: str, visible: bool
    ) -> list[str]:
        with self.connection() as conn:
            if visible:
                conn.execute(
                    "DELETE FROM hidden_models WHERE user_id=? AND model_id=?",
                    (user_id, model_id),
                )
            else:
                conn.execute(
                    "INSERT OR IGNORE INTO hidden_models (user_id,model_id,created_at)"
                    " VALUES(?,?,?)",
                    (user_id, model_id, _now()),
                )
        return self.hidden_model_ids(user_id)
