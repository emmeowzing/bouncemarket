-- query: contains
-- Input: exact alias. Result: presence row. Read-only.
SELECT 1 FROM aliases WHERE alias = ?
-- query: inventory
-- Inputs: literal prefix length and prefix. Result: count and uncompressed numerical bytes. Read-only.
SELECT count(*), coalesce(sum(payload_bytes), 0) FROM trajectories WHERE substr(round_id, 1, ?) = ?
-- query: alias
-- Input: exact alias. Result: bound motion digest, if present. Read-only.
SELECT fingerprint FROM aliases WHERE alias = ?
-- query: named
-- Input: round identity. Result: existing motion digest, if present. Read-only.
SELECT fingerprint FROM trajectories WHERE round_id = ?
-- query: outcome
-- Input: motion digest. Result: recorded settlement, if present. Read-only.
SELECT outcome FROM trajectories WHERE fingerprint = ?
-- query: insert_record
-- Inputs: fingerprint, round ID, outcome, expanded length, compressed JSON. Adds unique motion.
INSERT OR IGNORE INTO trajectories VALUES (?, ?, ?, ?, ?)
-- query: insert_alias
-- Inputs: alias and existing fingerprint. Adds another identity for matching motion.
INSERT OR IGNORE INTO aliases VALUES (?, ?)
-- query: records
-- Inputs: literal prefix length, prefix, limit, offset. Stable bounded record page.
SELECT fingerprint, round_id, outcome, payload_bytes, payload FROM trajectories
WHERE substr(round_id, 1, ?) = ? ORDER BY round_id LIMIT ? OFFSET ?
-- query: objects
-- Result: every explicit schema object. Used before queries against archive data.
SELECT type, name, sql FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%' ORDER BY name
-- query: scope
-- Result: optional owner scope digest; read-only.
SELECT value FROM metadata WHERE key = 'scope'
-- query: bind_scope
-- Input: bounded non-sensitive scope digest. Adds the initial source/settings owner.
INSERT INTO metadata VALUES ('scope', ?)
-- query: begin
-- Serialize the owning cache mutation before conflict checks; the caller commits or rolls back.
BEGIN IMMEDIATE
