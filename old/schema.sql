-- Database schema for Cloudflare D1
-- Run this with: wrangler d1 execute video-fingerprints --file=schema.sql

CREATE TABLE fingerprints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fingerprint_code TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    year INTEGER,
    duration_minutes INTEGER,
    content_type TEXT DEFAULT 'movie', -- 'movie' or 'episode'
    confidence_level TEXT DEFAULT 'unverified', -- 'verified' or 'unverified'
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    contributor_hash TEXT, -- Anonymous contributor ID
    verification_count INTEGER DEFAULT 1,
    -- Metadata fields for enhanced identification
    directors TEXT, -- JSON array of director names
    cast_members TEXT, -- JSON array of cast member names
    writers TEXT, -- JSON array of writer names
    metadata_fingerprint TEXT, -- Combined metadata signature for fast searching
    imdb_id TEXT, -- Optional IMDB identifier
    tmdb_id TEXT -- Optional TMDB identifier
);

-- Indexes for fast lookups
CREATE INDEX idx_fingerprint_code ON fingerprints(fingerprint_code);
CREATE INDEX idx_title ON fingerprints(title);
CREATE INDEX idx_confidence ON fingerprints(confidence_level);
CREATE INDEX idx_created_at ON fingerprints(created_at);
CREATE INDEX idx_content_type ON fingerprints(content_type);
CREATE INDEX idx_metadata_fingerprint ON fingerprints(metadata_fingerprint);
CREATE INDEX idx_year ON fingerprints(year);
CREATE INDEX idx_imdb_id ON fingerprints(imdb_id);
CREATE INDEX idx_tmdb_id ON fingerprints(tmdb_id);

-- Optional: Create a view for verified fingerprints only
CREATE VIEW verified_fingerprints AS
SELECT * FROM fingerprints 
WHERE confidence_level = 'verified'
ORDER BY verification_count DESC;
