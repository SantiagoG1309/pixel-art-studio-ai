"""Base de datos SQLite: proyectos independientes y versiones.

Se usa una sola conexion protegida por un lock (SQLite es rapido y el volumen
de datos es pequeno). Las imagenes van en base64 dentro del JSON del documento,
de modo que un proyecto se puede copiar como un unico archivo .sqlite.
"""

from __future__ import annotations

import base64
import io
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str = "") -> str:
    suffix = uuid.uuid4().hex[:12]
    return f"{prefix}{suffix}" if prefix else suffix


def encode_png(image: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(image, "RGBA").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_png(data: str) -> np.ndarray | None:
    if not data:
        return None
    from PIL import Image

    try:
        raw = base64.b64decode(data)
        with Image.open(io.BytesIO(raw)) as im:
            return np.array(im.convert("RGBA"), dtype=np.uint8)
    except Exception:  # noqa: BLE001
        return None


# ----------------------------------------------------------------------
class ProjectDatabase:
    """Acceso unico a proyectos, personajes, animaciones y hojas."""

    def __init__(self, path: Path | str | None = None) -> None:
        if path is None:
            from ..core.config import projects_dir

            path = projects_dir() / "library.sqlite"
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._migrate()

    # ------------------------------------------------------------------
    def _migrate(self) -> None:
        with self._lock:
            self._conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def integrity_check(self) -> bool:
        """Comprueba la base con SQLite (``PRAGMA integrity_check``)."""
        try:
            rows = self._rows("PRAGMA integrity_check")
        except sqlite3.Error:
            return False
        return bool(rows) and str(rows[0][0]).strip().lower() == "ok"

    def _rows(self, sql: str, params: Iterable = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, tuple(params)).fetchall())

    def _exec(self, sql: str, params: Iterable = ()) -> None:
        with self._lock:
            self._conn.execute(sql, tuple(params))
            self._conn.commit()

    # -- proyectos -----------------------------------------------------
    def create_project(
        self,
        name: str,
        *,
        kind: str = "character",
        description: str = "",
        settings: dict[str, Any] | None = None,
        thumbnail: np.ndarray | None = None,
        project_id: str | None = None,
    ) -> str:
        pid = project_id or new_id("prj_")
        stamp = now()
        self._exec(
            "INSERT INTO projects(id, name, kind, description, created_at, updated_at, "
            "settings, thumbnail) VALUES (?,?,?,?,?,?,?,?)",
            (
                pid,
                name,
                kind,
                description,
                stamp,
                stamp,
                json.dumps(settings or {}, ensure_ascii=False),
                encode_png(thumbnail) if thumbnail is not None else "",
            ),
        )
        return pid

    def list_projects(self) -> list[dict[str, Any]]:
        rows = self._rows(
            "SELECT id, name, kind, description, created_at, updated_at "
            "FROM projects ORDER BY updated_at DESC"
        )
        return [dict(row) for row in rows]

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        rows = self._rows("SELECT * FROM projects WHERE id = ?", (project_id,))
        if not rows:
            return None
        data = dict(rows[0])
        data["settings"] = _json(data.get("settings"), {})
        return data

    def update_project(
        self,
        project_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        settings: dict[str, Any] | None = None,
        thumbnail: np.ndarray | None = None,
    ) -> None:
        fields = ["updated_at = ?"]
        params: list[Any] = [now()]
        if name is not None:
            fields.append("name = ?")
            params.append(name)
        if description is not None:
            fields.append("description = ?")
            params.append(description)
        if settings is not None:
            fields.append("settings = ?")
            params.append(json.dumps(settings, ensure_ascii=False))
        if thumbnail is not None:
            fields.append("thumbnail = ?")
            params.append(encode_png(thumbnail))
        params.append(project_id)
        self._exec(f"UPDATE projects SET {', '.join(fields)} WHERE id = ?", params)

    def delete_project(self, project_id: str) -> None:
        self._exec("DELETE FROM projects WHERE id = ?", (project_id,))

    def project_thumbnail(self, project_id: str) -> np.ndarray | None:
        rows = self._rows("SELECT thumbnail FROM projects WHERE id = ?", (project_id,))
        return decode_png(rows[0]["thumbnail"]) if rows else None

    # -- personajes ----------------------------------------------------
    def save_character(
        self,
        project_id: str,
        name: str,
        spec: dict[str, Any],
        document: dict[str, Any],
        *,
        ficha: str = "",
        character_id: str | None = None,
        keep_versions: int = 25,
        note: str = "",
    ) -> str:
        cid = character_id or new_id("chr_")
        stamp = now()
        species = str(spec.get("species_id", ""))
        existing = self._rows("SELECT id FROM characters WHERE id = ?", (cid,))
        if existing:
            self._exec(
                "UPDATE characters SET name=?, species_id=?, spec=?, document=?, "
                "ficha=?, updated_at=? WHERE id=?",
                (
                    name,
                    species,
                    json.dumps(spec),
                    json.dumps(document),
                    ficha,
                    stamp,
                    cid,
                ),
            )
        else:
            self._exec(
                "INSERT INTO characters(id, project_id, name, species_id, spec, document, "
                "ficha, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    cid,
                    project_id,
                    name,
                    species,
                    json.dumps(spec),
                    json.dumps(document),
                    ficha,
                    stamp,
                    stamp,
                ),
            )
        self._add_version(cid, spec, document, note=note or "guardado")
        self._trim_versions(cid, keep_versions)
        self.update_project(project_id)
        return cid

    def _add_version(
        self,
        character_id: str,
        spec: dict[str, Any],
        document: dict[str, Any],
        *,
        note: str = "",
    ) -> None:
        rows = self._rows(
            "SELECT COALESCE(MAX(version), 0) AS v FROM character_versions "
            "WHERE character_id = ?",
            (character_id,),
        )
        version = int(rows[0]["v"]) + 1 if rows else 1
        self._exec(
            "INSERT INTO character_versions(character_id, version, spec, document, "
            "note, created_at) VALUES (?,?,?,?,?,?)",
            (
                character_id,
                version,
                json.dumps(spec),
                json.dumps(document),
                note,
                now(),
            ),
        )

    def _trim_versions(self, character_id: str, keep: int) -> None:
        keep = max(1, int(keep))
        self._exec(
            "DELETE FROM character_versions WHERE character_id = ? AND id NOT IN "
            "(SELECT id FROM character_versions WHERE character_id = ? "
            "ORDER BY version DESC LIMIT ?)",
            (character_id, character_id, keep),
        )

    def list_characters(self, project_id: str) -> list[dict[str, Any]]:
        rows = self._rows(
            "SELECT id, project_id, name, species_id, ficha, created_at, updated_at "
            "FROM characters WHERE project_id = ? ORDER BY updated_at DESC",
            (project_id,),
        )
        return [dict(row) for row in rows]

    def get_character(self, character_id: str) -> dict[str, Any] | None:
        rows = self._rows("SELECT * FROM characters WHERE id = ?", (character_id,))
        if not rows:
            return None
        data = dict(rows[0])
        data["spec"] = _json(data.get("spec"), {})
        data["document"] = _json(data.get("document"), {})
        return data

    def delete_character(self, character_id: str) -> None:
        self._exec("DELETE FROM characters WHERE id = ?", (character_id,))

    def character_versions(self, character_id: str) -> list[dict[str, Any]]:
        rows = self._rows(
            "SELECT id, version, note, created_at FROM character_versions "
            "WHERE character_id = ? ORDER BY version DESC",
            (character_id,),
        )
        return [dict(row) for row in rows]

    def get_version(self, character_id: str, version: int) -> dict[str, Any] | None:
        rows = self._rows(
            "SELECT * FROM character_versions WHERE character_id = ? AND version = ?",
            (character_id, version),
        )
        if not rows:
            return None
        data = dict(rows[0])
        data["spec"] = _json(data.get("spec"), {})
        data["document"] = _json(data.get("document"), {})
        return data

    # -- animaciones ---------------------------------------------------
    def save_animation(
        self,
        project_id: str,
        name: str,
        plan: dict[str, Any],
        frames: list[dict[str, Any]],
        meta: dict[str, Any],
        *,
        character_id: str | None = None,
        animation_id: str | None = None,
    ) -> str:
        aid = animation_id or new_id("ani_")
        stamp = now()
        existing = self._rows("SELECT id FROM animations WHERE id = ?", (aid,))
        action = str(plan.get("action", "custom"))
        payload = (
            name,
            action,
            character_id,
            json.dumps(plan),
            json.dumps(meta),
            json.dumps(frames),
            stamp,
            aid,
        )
        if existing:
            self._exec(
                "UPDATE animations SET name=?, action=?, character_id=?, plan=?, "
                "meta=?, frames=?, updated_at=? WHERE id=?",
                payload,
            )
        else:
            self._exec(
                "INSERT INTO animations(id, project_id, name, action, character_id, "
                "plan, meta, frames, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    aid,
                    project_id,
                    name,
                    action,
                    character_id,
                    json.dumps(plan),
                    json.dumps(meta),
                    json.dumps(frames),
                    stamp,
                    stamp,
                ),
            )
        self.update_project(project_id)
        return aid

    def list_animations(self, project_id: str) -> list[dict[str, Any]]:
        rows = self._rows(
            "SELECT id, name, action, character_id, meta, created_at, updated_at "
            "FROM animations WHERE project_id = ? ORDER BY updated_at DESC",
            (project_id,),
        )
        out = []
        for row in rows:
            data = dict(row)
            data["meta"] = _json(data.get("meta"), {})
            out.append(data)
        return out

    def get_animation(self, animation_id: str) -> dict[str, Any] | None:
        rows = self._rows("SELECT * FROM animations WHERE id = ?", (animation_id,))
        if not rows:
            return None
        data = dict(rows[0])
        data["plan"] = _json(data.get("plan"), {})
        data["meta"] = _json(data.get("meta"), {})
        data["frames"] = _json(data.get("frames"), [])
        return data

    def delete_animation(self, animation_id: str) -> None:
        self._exec("DELETE FROM animations WHERE id = ?", (animation_id,))

    # -- hojas ---------------------------------------------------------
    def save_spritesheet(
        self,
        project_id: str,
        name: str,
        image: np.ndarray,
        grid: dict[str, Any],
        frames: list[np.ndarray],
        meta: dict[str, Any] | None = None,
        *,
        sheet_id: str | None = None,
    ) -> str:
        sid = sheet_id or new_id("shr_")
        stamp = now()
        payload = (
            name,
            encode_png(image),
            json.dumps(grid),
            json.dumps([encode_png(f) for f in frames]),
            json.dumps(meta or {}),
            stamp,
        )
        existing = self._rows("SELECT id FROM spritesheets WHERE id = ?", (sid,))
        if existing:
            self._exec(
                "UPDATE spritesheets SET name=?, image=?, grid=?, frames=?, meta=?, "
                "updated_at=? WHERE id=?",
                payload + (sid,),
            )
        else:
            self._exec(
                "INSERT INTO spritesheets(id, project_id, name, image, grid, frames, "
                "meta, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (sid, project_id) + payload[:5] + (stamp, stamp),
            )
        self.update_project(project_id)
        return sid

    def list_spritesheets(self, project_id: str) -> list[dict[str, Any]]:
        rows = self._rows(
            "SELECT id, name, meta, created_at, updated_at FROM spritesheets "
            "WHERE project_id = ? ORDER BY updated_at DESC",
            (project_id,),
        )
        out = []
        for row in rows:
            data = dict(row)
            data["meta"] = _json(data.get("meta"), {})
            out.append(data)
        return out

    def get_spritesheet(self, sheet_id: str) -> dict[str, Any] | None:
        rows = self._rows("SELECT * FROM spritesheets WHERE id = ?", (sheet_id,))
        if not rows:
            return None
        data = dict(rows[0])
        data["grid"] = _json(data.get("grid"), {})
        data["meta"] = _json(data.get("meta"), {})
        data["image_array"] = decode_png(data.get("image", ""))
        data["frame_arrays"] = [
            arr
            for arr in (decode_png(f) for f in _json(data.get("frames"), []))
            if arr is not None
        ]
        return data

    # -- assets --------------------------------------------------------
    def save_asset(
        self,
        project_id: str,
        kind: str,
        name: str,
        document: dict[str, Any],
        *,
        image: np.ndarray | None = None,
        notes: str = "",
        asset_id: str | None = None,
    ) -> str:
        aid = asset_id or new_id("ast_")
        stamp = now()
        existing = self._rows("SELECT id FROM assets WHERE id = ?", (aid,))
        if existing:
            self._exec(
                "UPDATE assets SET kind=?, name=?, document=?, image=?, notes=?, "
                "updated_at=? WHERE id=?",
                (
                    kind,
                    name,
                    json.dumps(document),
                    encode_png(image) if image is not None else "",
                    notes,
                    stamp,
                    aid,
                ),
            )
        else:
            self._exec(
                "INSERT INTO assets(id, project_id, kind, name, document, image, notes, "
                "created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    aid,
                    project_id,
                    kind,
                    name,
                    json.dumps(document),
                    encode_png(image) if image is not None else "",
                    notes,
                    stamp,
                    stamp,
                ),
            )
        return aid

    def list_assets(
        self, project_id: str, kind: str | None = None
    ) -> list[dict[str, Any]]:
        if kind:
            rows = self._rows(
                "SELECT id, kind, name, notes, updated_at FROM assets "
                "WHERE project_id = ? AND kind = ? ORDER BY updated_at DESC",
                (project_id, kind),
            )
        else:
            rows = self._rows(
                "SELECT id, kind, name, notes, updated_at FROM assets "
                "WHERE project_id = ? ORDER BY updated_at DESC",
                (project_id,),
            )
        return [dict(row) for row in rows]

    # -- paletas -------------------------------------------------------
    def save_palette(
        self,
        name: str,
        colors: list[str],
        roles: dict[str, Any] | None = None,
        *,
        project_id: str | None = None,
        palette_id: str | None = None,
    ) -> str:
        pid = palette_id or new_id("pal_")
        self._exec(
            "INSERT OR REPLACE INTO palettes(id, project_id, name, colors, roles, "
            "created_at) VALUES (?,?,?,?,?,?)",
            (
                pid,
                project_id,
                name,
                json.dumps(colors),
                json.dumps(roles or {}),
                now(),
            ),
        )
        return pid

    def list_palettes(self, project_id: str | None = None) -> list[dict[str, Any]]:
        if project_id:
            rows = self._rows(
                "SELECT * FROM palettes WHERE project_id = ? OR project_id IS NULL "
                "ORDER BY name",
                (project_id,),
            )
        else:
            rows = self._rows("SELECT * FROM palettes ORDER BY name")
        out = []
        for row in rows:
            data = dict(row)
            data["colors"] = _json(data.get("colors"), [])
            data["roles"] = _json(data.get("roles"), {})
            out.append(data)
        return out

    # -- referencias ---------------------------------------------------
    def add_reference(
        self,
        project_id: str,
        name: str,
        *,
        path: str = "",
        image: np.ndarray | None = None,
        notes: str = "",
    ) -> str:
        rid = new_id("ref_")
        self._exec(
            "INSERT INTO references_table(id, project_id, name, path, image, notes, "
            "created_at) VALUES (?,?,?,?,?,?,?)",
            (
                rid,
                project_id,
                name,
                path,
                encode_png(image) if image is not None else "",
                notes,
                now(),
            ),
        )
        return rid

    def list_references(self, project_id: str) -> list[dict[str, Any]]:
        rows = self._rows(
            "SELECT id, name, path, notes, created_at FROM references_table "
            "WHERE project_id = ? ORDER BY created_at DESC",
            (project_id,),
        )
        return [dict(row) for row in rows]

    def get_reference(self, reference_id: str) -> dict[str, Any] | None:
        rows = self._rows(
            "SELECT * FROM references_table WHERE id = ?", (reference_id,)
        )
        if not rows:
            return None
        data = dict(rows[0])
        data["image_array"] = decode_png(data.get("image", ""))
        return data

    def delete_reference(self, reference_id: str) -> None:
        self._exec("DELETE FROM references_table WHERE id = ?", (reference_id,))

    # -- evaluaciones --------------------------------------------------
    def save_evaluation(
        self,
        project_id: str | None,
        target: str,
        score: int,
        verdict: str,
        report: dict[str, Any],
    ) -> int:
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO evaluations(project_id, target, score, verdict, report, "
                "created_at) VALUES (?,?,?,?,?,?)",
                (project_id, target, int(score), verdict, json.dumps(report), now()),
            )
            self._conn.commit()
            return int(cursor.lastrowid or 0)

    def list_evaluations(
        self, project_id: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        if project_id:
            rows = self._rows(
                "SELECT * FROM evaluations WHERE project_id = ? "
                "ORDER BY id DESC LIMIT ?",
                (project_id, limit),
            )
        else:
            rows = self._rows(
                "SELECT * FROM evaluations ORDER BY id DESC LIMIT ?", (limit,)
            )
        out = []
        for row in rows:
            data = dict(row)
            data["report"] = _json(data.get("report"), {})
            out.append(data)
        return out

    # -- ajustes clave/valor -------------------------------------------
    def set_setting(self, key: str, value: Any) -> None:
        self._exec(
            "INSERT OR REPLACE INTO settings_kv(key, value) VALUES (?,?)",
            (key, json.dumps(value)),
        )

    def get_setting(self, key: str, default: Any = None) -> Any:
        rows = self._rows("SELECT value FROM settings_kv WHERE key = ?", (key,))
        return _json(rows[0]["value"], default) if rows else default

    # -- utilidades ----------------------------------------------------
    def stats(self) -> dict[str, int]:
        return {
            "proyectos": int(self._rows("SELECT COUNT(*) c FROM projects")[0]["c"]),
            "personajes": int(self._rows("SELECT COUNT(*) c FROM characters")[0]["c"]),
            "animaciones": int(self._rows("SELECT COUNT(*) c FROM animations")[0]["c"]),
            "hojas": int(self._rows("SELECT COUNT(*) c FROM spritesheets")[0]["c"]),
            "assets": int(self._rows("SELECT COUNT(*) c FROM assets")[0]["c"]),
        }


def _json(value: Any, default: Any) -> Any:
    if value in (None, ""):
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return default
