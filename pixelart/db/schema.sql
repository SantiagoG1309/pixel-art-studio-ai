-- Pixel Art Studio AI · esquema SQLite
-- Cada proyecto es independiente: personajes, animaciones, hojas, paletas y
-- referencias se guardan por proyecto, sin compartir estado.

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS projects (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    kind        TEXT NOT NULL DEFAULT 'character',   -- character | animation | spritesheet | asset
    description TEXT DEFAULT '',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    settings    TEXT DEFAULT '{}',                   -- JSON (resolucion, fps, motor...)
    thumbnail   TEXT DEFAULT ''                      -- PNG en base64
);

CREATE TABLE IF NOT EXISTS characters (
    id          TEXT PRIMARY KEY,
    project_id  TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name        TEXT NOT NULL,
    species_id  TEXT DEFAULT 'human',
    spec        TEXT NOT NULL DEFAULT '{}',          -- CharacterSpec en JSON
    document    TEXT NOT NULL DEFAULT '{}',          -- PixelDocument (capas base64)
    ficha       TEXT DEFAULT '',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS character_versions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    version     INTEGER NOT NULL,
    spec        TEXT NOT NULL DEFAULT '{}',
    document    TEXT NOT NULL DEFAULT '{}',
    note        TEXT DEFAULT '',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS animations (
    id          TEXT PRIMARY KEY,
    project_id  TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    character_id TEXT,
    name        TEXT NOT NULL,
    action      TEXT DEFAULT 'idle',
    plan        TEXT NOT NULL DEFAULT '{}',          -- AnimationPlan (10 puntos)
    meta        TEXT NOT NULL DEFAULT '{}',          -- fps, frames, size, loop
    frames      TEXT NOT NULL DEFAULT '[]',          -- lista de PixelDocument
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS spritesheets (
    id          TEXT PRIMARY KEY,
    project_id  TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name        TEXT NOT NULL,
    image       TEXT NOT NULL DEFAULT '',            -- PNG base64 de la hoja
    grid        TEXT NOT NULL DEFAULT '{}',
    frames      TEXT NOT NULL DEFAULT '[]',          -- fotogramas recortados (PNG base64)
    meta        TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assets (
    id          TEXT PRIMARY KEY,
    project_id  TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    kind        TEXT NOT NULL DEFAULT 'object',      -- object | enemy | npc | prop
    name        TEXT NOT NULL,
    document    TEXT NOT NULL DEFAULT '{}',
    image       TEXT NOT NULL DEFAULT '',
    notes       TEXT DEFAULT '',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS palettes (
    id          TEXT PRIMARY KEY,
    project_id  TEXT REFERENCES projects(id) ON DELETE CASCADE,
    name        TEXT NOT NULL,
    colors      TEXT NOT NULL DEFAULT '[]',          -- lista de #rrggbb
    roles       TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS references_table (
    id          TEXT PRIMARY KEY,
    project_id  TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name        TEXT NOT NULL,
    path        TEXT DEFAULT '',
    image       TEXT DEFAULT '',                     -- PNG base64 (si se importa)
    notes       TEXT DEFAULT '',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id  TEXT REFERENCES projects(id) ON DELETE CASCADE,
    target      TEXT NOT NULL DEFAULT '',            -- character:<id> / animation:<id>
    score       INTEGER DEFAULT 0,
    verdict     TEXT DEFAULT '',
    report      TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS settings_kv (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_characters_project ON characters(project_id);
CREATE INDEX IF NOT EXISTS idx_animations_project ON animations(project_id);
CREATE INDEX IF NOT EXISTS idx_animations_character ON animations(character_id);
CREATE INDEX IF NOT EXISTS idx_versions_character ON character_versions(character_id);
CREATE INDEX IF NOT EXISTS idx_sheets_project ON spritesheets(project_id);
CREATE INDEX IF NOT EXISTS idx_assets_project ON assets(project_id);
CREATE INDEX IF NOT EXISTS idx_refs_project ON references_table(project_id);
CREATE INDEX IF NOT EXISTS idx_eval_project ON evaluations(project_id);

INSERT INTO schema_version(version)
SELECT 1 WHERE NOT EXISTS (SELECT 1 FROM schema_version);
