-- Cache complete public motion only. A fingerprint owns one independent drop;
-- aliases retain known public card identities without duplicating training data.
CREATE TABLE trajectories (
    fingerprint TEXT PRIMARY KEY,
    round_id TEXT NOT NULL UNIQUE,
    outcome TEXT NOT NULL CHECK (outcome IN ('left', 'right')),
    payload_bytes INTEGER NOT NULL CHECK (payload_bytes > 0),
    payload BLOB NOT NULL
);
CREATE TABLE aliases (
    alias TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL REFERENCES trajectories(fingerprint)
);
CREATE TABLE metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL CHECK (length(value) <= 256)
);
PRAGMA user_version = 1;
