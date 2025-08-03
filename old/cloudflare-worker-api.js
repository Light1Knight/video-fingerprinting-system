/**
 * Cloudflare Workers API for Video Fingerprinting Database
 * Uses Cloudflare D1 database for storage
 */

// Database schema (run this in D1 console to set up):
/*
CREATE TABLE fingerprints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fingerprint_code TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    year INTEGER,
    duration_minutes INTEGER,
    content_type TEXT, -- 'movie' or 'episode'
    confidence_level TEXT, -- 'verified' or 'unverified'
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    contributor_hash TEXT, -- Anonymous contributor ID
    verification_count INTEGER DEFAULT 1,
    -- Metadata fields
    directors TEXT, -- JSON array of director names
    cast_members TEXT, -- JSON array of cast member names
    writers TEXT, -- JSON array of writer names
    metadata_fingerprint TEXT, -- Combined metadata signature for fast searching
    imdb_id TEXT, -- Optional IMDB identifier
    tmdb_id TEXT -- Optional TMDB identifier
);

CREATE INDEX idx_fingerprint_code ON fingerprints(fingerprint_code);
CREATE INDEX idx_title ON fingerprints(title);
CREATE INDEX idx_confidence ON fingerprints(confidence_level);
CREATE INDEX idx_created_at ON fingerprints(created_at);
CREATE INDEX idx_metadata_fingerprint ON fingerprints(metadata_fingerprint);
CREATE INDEX idx_year ON fingerprints(year);
CREATE INDEX idx_imdb_id ON fingerprints(imdb_id);
*/

export default {
    async fetch(request, env, ctx) {
        // CORS headers for all responses
        const corsHeaders = {
            'Access-Control-Allow-Origin': '*',
            'Access-Control-Allow-Methods': 'GET, POST, PUT, DELETE, OPTIONS',
            'Access-Control-Allow-Headers': 'Content-Type, Authorization',
            'Access-Control-Max-Age': '86400',
        };

        // Handle CORS preflight requests
        if (request.method === 'OPTIONS') {
            return new Response(null, { headers: corsHeaders });
        }

        const url = new URL(request.url);
        const path = url.pathname;

        try {
            let response;

            switch (path) {
                case '/health':
                    response = await handleHealth();
                    break;
                
                case '/search':
                    response = await handleSearch(request, env);
                    break;
                
                case '/search-metadata':
                    response = await handleMetadataSearch(request, env);
                    break;
                
                case '/contribute':
                    response = await handleContribute(request, env);
                    break;
                
                case '/stats':
                    response = await handleStats(env);
                    break;
                
                case '/verify':
                    response = await handleVerify(request, env);
                    break;
                
                default:
                    response = new Response('Not Found', { status: 404 });
            }

            // Add CORS headers to all responses
            Object.entries(corsHeaders).forEach(([key, value]) => {
                response.headers.set(key, value);
            });

            return response;

        } catch (error) {
            console.error('API Error:', error);
            const errorResponse = new Response(
                JSON.stringify({ 
                    error: 'Internal Server Error',
                    message: error.message 
                }), 
                { 
                    status: 500,
                    headers: { 'Content-Type': 'application/json' }
                }
            );

            Object.entries(corsHeaders).forEach(([key, value]) => {
                errorResponse.headers.set(key, value);
            });

            return errorResponse;
        }
    }
};

/**
 * Health check endpoint
 */
async function handleHealth() {
    return new Response(
        JSON.stringify({ 
            status: 'healthy',
            service: 'video-fingerprinting-api',
            version: '1.0.0',
            timestamp: new Date().toISOString()
        }),
        { 
            headers: { 'Content-Type': 'application/json' } 
        }
    );
}

/**
 * Search for fingerprints (4-step algorithm)
 */
async function handleSearch(request, env) {
    if (request.method !== 'POST') {
        return new Response('Method not allowed', { status: 405 });
    }

    const body = await request.json();
    const { fingerprint_code } = body;

    if (!fingerprint_code) {
        return new Response(
            JSON.stringify({ error: 'fingerprint_code is required' }),
            { status: 400, headers: { 'Content-Type': 'application/json' } }
        );
    }

    // 4-step search algorithm (from smart_fingerprint_api.py)
    
    // Step 1: Exact match
    let stmt = env.DB.prepare('SELECT * FROM fingerprints WHERE fingerprint_code = ? ORDER BY confidence_level DESC, verification_count DESC');
    let results = await stmt.bind(fingerprint_code).all();
    
    if (results.results.length > 0) {
        return new Response(
            JSON.stringify({
                matches: results.results,
                match_type: 'exact',
                confidence: 'high'
            }),
            { headers: { 'Content-Type': 'application/json' } }
        );
    }

    // Step 2: Prefix match (base code without checksum)
    const baseCode = fingerprint_code.split('-')[0];
    stmt = env.DB.prepare('SELECT * FROM fingerprints WHERE fingerprint_code LIKE ? ORDER BY confidence_level DESC, verification_count DESC');
    results = await stmt.bind(baseCode + '%').all();
    
    if (results.results.length > 0) {
        return new Response(
            JSON.stringify({
                matches: results.results,
                match_type: 'prefix',
                confidence: 'medium'
            }),
            { headers: { 'Content-Type': 'application/json' } }
        );
    }

    // Step 3: Partial segments (check individual segments)
    const segments = baseCode.match(/.{24}/g) || [];
    if (segments.length > 1) {
        const segmentQueries = segments.map(segment => `fingerprint_code LIKE '%${segment}%'`);
        const query = `SELECT *, COUNT(*) as segment_matches FROM fingerprints WHERE ${segmentQueries.join(' OR ')} GROUP BY fingerprint_code HAVING segment_matches >= 2 ORDER BY segment_matches DESC, confidence_level DESC LIMIT 10`;
        
        stmt = env.DB.prepare(query);
        results = await stmt.all();
        
        if (results.results.length > 0) {
            return new Response(
                JSON.stringify({
                    matches: results.results,
                    match_type: 'partial',
                    confidence: 'low'
                }),
                { headers: { 'Content-Type': 'application/json' } }
            );
        }
    }

    // Step 4: No matches found
    return new Response(
        JSON.stringify({
            matches: [],
            match_type: 'none',
            confidence: 'none'
        }),
        { headers: { 'Content-Type': 'application/json' } }
    );
}

/**
 * Contribute new fingerprint to database
 */
async function handleContribute(request, env) {
    if (request.method !== 'POST') {
        return new Response('Method not allowed', { status: 405 });
    }

    const body = await request.json();
    const { 
        fingerprint_code, 
        title, 
        year, 
        duration_minutes, 
        content_type = 'movie',
        contributor_hash,
        // Metadata fields
        directors,
        cast_members,
        writers,
        imdb_id,
        tmdb_id
    } = body;

    if (!fingerprint_code || !title) {
        return new Response(
            JSON.stringify({ error: 'fingerprint_code and title are required' }),
            { status: 400, headers: { 'Content-Type': 'application/json' } }
        );
    }

    try {
        // Check if fingerprint already exists
        let stmt = env.DB.prepare('SELECT * FROM fingerprints WHERE fingerprint_code = ?');
        let existing = await stmt.bind(fingerprint_code).first();

        if (existing) {
            // Update verification count and confidence
            if (existing.title.toLowerCase() === title.toLowerCase()) {
                // Same title - increase verification count
                stmt = env.DB.prepare(`
                    UPDATE fingerprints 
                    SET verification_count = verification_count + 1,
                        confidence_level = CASE 
                            WHEN verification_count >= 3 THEN 'verified'
                            ELSE confidence_level
                        END,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE fingerprint_code = ?
                `);
                await stmt.bind(fingerprint_code).run();

                return new Response(
                    JSON.stringify({
                        message: 'Fingerprint verification increased',
                        action: 'verified',
                        verification_count: existing.verification_count + 1
                    }),
                    { headers: { 'Content-Type': 'application/json' } }
                );
            } else {
                // Different title - potential conflict
                return new Response(
                    JSON.stringify({
                        message: 'Fingerprint conflict detected',
                        action: 'conflict',
                        existing_title: existing.title,
                        submitted_title: title
                    }),
                    { status: 409, headers: { 'Content-Type': 'application/json' } }
                );
            }
        } else {
            // New fingerprint - insert
            // Create metadata fingerprint for fast searching
            const metadataSignature = createMetadataSignature(title, year, directors, cast_members, writers);
            
            stmt = env.DB.prepare(`
                INSERT INTO fingerprints 
                (fingerprint_code, title, year, duration_minutes, content_type, confidence_level, contributor_hash,
                 directors, cast_members, writers, metadata_fingerprint, imdb_id, tmdb_id)
                VALUES (?, ?, ?, ?, ?, 'unverified', ?, ?, ?, ?, ?, ?, ?)
            `);
            
            await stmt.bind(
                fingerprint_code,
                title,
                year,
                duration_minutes,
                content_type,
                contributor_hash,
                directors ? JSON.stringify(directors) : null,
                cast_members ? JSON.stringify(cast_members) : null,
                writers ? JSON.stringify(writers) : null,
                metadataSignature,
                imdb_id,
                tmdb_id
            ).run();

            return new Response(
                JSON.stringify({
                    message: 'Fingerprint contributed successfully',
                    action: 'created',
                    confidence_level: 'unverified'
                }),
                { headers: { 'Content-Type': 'application/json' } }
            );
        }
    } catch (error) {
        console.error('Database error:', error);
        return new Response(
            JSON.stringify({ error: 'Database operation failed' }),
            { status: 500, headers: { 'Content-Type': 'application/json' } }
        );
    }
}

/**
 * Get database statistics
 */
async function handleStats(env) {
    try {
        // Get total counts
        let stmt = env.DB.prepare('SELECT COUNT(*) as total FROM fingerprints');
        let total = await stmt.first();

        // Get verified counts
        stmt = env.DB.prepare('SELECT COUNT(*) as verified FROM fingerprints WHERE confidence_level = "verified"');
        let verified = await stmt.first();

        // Get content type breakdown
        stmt = env.DB.prepare('SELECT content_type, COUNT(*) as count FROM fingerprints GROUP BY content_type');
        let contentTypes = await stmt.all();

        // Get recent contributions (last 7 days)
        stmt = env.DB.prepare('SELECT COUNT(*) as recent FROM fingerprints WHERE created_at >= datetime("now", "-7 days")');
        let recent = await stmt.first();

        return new Response(
            JSON.stringify({
                total_fingerprints: total.total,
                verified_fingerprints: verified.verified,
                unverified_fingerprints: total.total - verified.verified,
                content_types: contentTypes.results,
                recent_contributions: recent.recent,
                verification_percentage: total.total > 0 ? Math.round((verified.verified / total.total) * 100) : 0
            }),
            { headers: { 'Content-Type': 'application/json' } }
        );
    } catch (error) {
        console.error('Stats error:', error);
        return new Response(
            JSON.stringify({ error: 'Failed to get statistics' }),
            { status: 500, headers: { 'Content-Type': 'application/json' } }
        );
    }
}

/**
 * Manually verify a fingerprint (admin function)
 */
async function handleVerify(request, env) {
    if (request.method !== 'POST') {
        return new Response('Method not allowed', { status: 405 });
    }

    // Simple API key authentication (replace with proper auth)
    const authHeader = request.headers.get('Authorization');
    if (!authHeader || !authHeader.startsWith('Bearer ')) {
        return new Response('Unauthorized', { status: 401 });
    }

    const body = await request.json();
    const { fingerprint_code, verified = true } = body;

    if (!fingerprint_code) {
        return new Response(
            JSON.stringify({ error: 'fingerprint_code is required' }),
            { status: 400, headers: { 'Content-Type': 'application/json' } }
        );
    }

    try {
        const confidence_level = verified ? 'verified' : 'unverified';
        const stmt = env.DB.prepare(`
            UPDATE fingerprints 
            SET confidence_level = ?, updated_at = CURRENT_TIMESTAMP
            WHERE fingerprint_code = ?
        `);
        
        const result = await stmt.bind(confidence_level, fingerprint_code).run();
        
        if (result.changes === 0) {
            return new Response(
                JSON.stringify({ error: 'Fingerprint not found' }),
                { status: 404, headers: { 'Content-Type': 'application/json' } }
            );
        }

        return new Response(
            JSON.stringify({
                message: 'Fingerprint verification updated',
                fingerprint_code,
                confidence_level
            }),
            { headers: { 'Content-Type': 'application/json' } }
        );
    } catch (error) {
        console.error('Verify error:', error);
        return new Response(
            JSON.stringify({ error: 'Failed to update verification' }),
            { status: 500, headers: { 'Content-Type': 'application/json' } }
        );
    }
}

/**
 * Handle metadata-based search
 * Searches using cast, directors, writers, title, and year
 */
async function handleMetadataSearch(request, env) {
    if (request.method !== 'POST') {
        return new Response(
            JSON.stringify({ error: 'Method not allowed' }),
            { status: 405, headers: { 'Content-Type': 'application/json' } }
        );
    }

    try {
        const { title, year, directors, cast, writers, threshold = 75 } = await request.json();

        if (!title) {
            return new Response(
                JSON.stringify({ error: 'Title is required for metadata search' }),
                { status: 400, headers: { 'Content-Type': 'application/json' } }
            );
        }

        // Build search query with multiple criteria
        let whereConditions = [];
        let params = [];
        
        // Title matching (fuzzy)
        whereConditions.push("title LIKE ?");
        params.push(`%${title.toLowerCase()}%`);
        
        // Year matching (exact or close)
        if (year) {
            whereConditions.push("(year = ? OR year = ? OR year = ?)");
            params.push(year, year - 1, year + 1);
        }
        
        const query = `
            SELECT *, 
                   CASE 
                       WHEN confidence_level = 'verified' THEN 1.2
                       ELSE 1.0
                   END as confidence_multiplier
            FROM fingerprints 
            WHERE ${whereConditions.join(' AND ')}
            ORDER BY confidence_multiplier DESC, verification_count DESC
            LIMIT 20
        `;

        const stmt = env.DB.prepare(query);
        const results = await stmt.bind(...params).all();

        if (results.results.length === 0) {
            return new Response(
                JSON.stringify({ 
                    matches: [],
                    total_results: 0,
                    search_type: 'metadata'
                }),
                { headers: { 'Content-Type': 'application/json' } }
            );
        }

        // Calculate similarity scores for each result
        const enrichedResults = results.results.map(row => {
            let similarity = 0;
            let components = {};

            // Title similarity (30% weight)
            const titleSimilarity = calculateStringSimilarity(title.toLowerCase(), row.title.toLowerCase());
            components.title = titleSimilarity;
            similarity += titleSimilarity * 0.30;

            // Year similarity (20% weight)
            if (year && row.year) {
                const yearDiff = Math.abs(year - row.year);
                const yearSimilarity = Math.max(0, 100 - (yearDiff * 10));
                components.year = yearSimilarity;
                similarity += yearSimilarity * 0.20;
            }

            // Director similarity (25% weight)
            if (directors && directors.length > 0 && row.directors) {
                try {
                    const dbDirectors = JSON.parse(row.directors);
                    const directorSimilarity = calculateArraySimilarity(directors, dbDirectors);
                    components.directors = directorSimilarity;
                    similarity += directorSimilarity * 0.25;
                } catch (e) {
                    components.directors = 0;
                }
            }

            // Cast similarity (15% weight)
            if (cast && cast.length > 0 && row.cast_members) {
                try {
                    const dbCast = JSON.parse(row.cast_members);
                    const castSimilarity = calculateArraySimilarity(cast, dbCast);
                    components.cast = castSimilarity;
                    similarity += castSimilarity * 0.15;
                } catch (e) {
                    components.cast = 0;
                }
            }

            // Writer similarity (10% weight)
            if (writers && writers.length > 0 && row.writers) {
                try {
                    const dbWriters = JSON.parse(row.writers);
                    const writerSimilarity = calculateArraySimilarity(writers, dbWriters);
                    components.writers = writerSimilarity;
                    similarity += writerSimilarity * 0.10;
                } catch (e) {
                    components.writers = 0;
                }
            }

            return {
                ...row,
                similarity_score: Math.round(similarity),
                similarity_components: components,
                confidence_multiplier: row.confidence_multiplier
            };
        });

        // Filter by threshold and sort by similarity
        const filteredResults = enrichedResults
            .filter(result => result.similarity_score >= threshold)
            .sort((a, b) => {
                // First by similarity score
                if (b.similarity_score !== a.similarity_score) {
                    return b.similarity_score - a.similarity_score;
                }
                // Then by confidence multiplier
                return b.confidence_multiplier - a.confidence_multiplier;
            });

        return new Response(
            JSON.stringify({
                matches: filteredResults,
                total_results: filteredResults.length,
                search_type: 'metadata',
                threshold_used: threshold
            }),
            { headers: { 'Content-Type': 'application/json' } }
        );

    } catch (error) {
        console.error('Metadata search error:', error);
        return new Response(
            JSON.stringify({ error: 'Failed to search metadata' }),
            { status: 500, headers: { 'Content-Type': 'application/json' } }
        );
    }
}

/**
 * Calculate string similarity using Levenshtein distance
 */
function calculateStringSimilarity(str1, str2) {
    if (!str1 || !str2) return 0;
    
    const len1 = str1.length;
    const len2 = str2.length;
    
    if (len1 === 0) return len2 === 0 ? 100 : 0;
    if (len2 === 0) return 0;
    
    const matrix = Array(len2 + 1).fill().map(() => Array(len1 + 1).fill(0));
    
    for (let i = 0; i <= len1; i++) matrix[0][i] = i;
    for (let j = 0; j <= len2; j++) matrix[j][0] = j;
    
    for (let j = 1; j <= len2; j++) {
        for (let i = 1; i <= len1; i++) {
            const cost = str1[i - 1] === str2[j - 1] ? 0 : 1;
            matrix[j][i] = Math.min(
                matrix[j - 1][i] + 1,
                matrix[j][i - 1] + 1,
                matrix[j - 1][i - 1] + cost
            );
        }
    }
    
    const distance = matrix[len2][len1];
    const maxLen = Math.max(len1, len2);
    return Math.round(((maxLen - distance) / maxLen) * 100);
}

/**
 * Calculate similarity between two arrays of strings
 */
function calculateArraySimilarity(arr1, arr2) {
    if (!arr1 || !arr2 || arr1.length === 0 || arr2.length === 0) return 0;
    
    let totalSimilarity = 0;
    let matches = 0;
    
    for (const item1 of arr1) {
        let bestMatch = 0;
        for (const item2 of arr2) {
            const similarity = calculateStringSimilarity(
                item1.toLowerCase().trim(),
                item2.toLowerCase().trim()
            );
            bestMatch = Math.max(bestMatch, similarity);
        }
        if (bestMatch > 70) { // Consider it a match if > 70% similar
            totalSimilarity += bestMatch;
            matches++;
        }
    }
    
    return matches > 0 ? Math.round(totalSimilarity / matches) : 0;
}

/**
 * Create a searchable metadata signature
 */
function createMetadataSignature(title, year, directors, cast, writers) {
    const parts = [];
    
    if (title) {
        parts.push(title.toLowerCase().replace(/[^\w\s]/g, '').trim());
    }
    
    if (year) {
        parts.push(year.toString());
    }
    
    if (directors && directors.length > 0) {
        parts.push('dir:' + directors.map(d => d.toLowerCase().replace(/[^\w\s]/g, '').trim()).join('|'));
    }
    
    if (cast && cast.length > 0) {
        // Only include top 5 cast members to keep signature manageable
        const topCast = cast.slice(0, 5);
        parts.push('cast:' + topCast.map(c => c.toLowerCase().replace(/[^\w\s]/g, '').trim()).join('|'));
    }
    
    if (writers && writers.length > 0) {
        parts.push('writer:' + writers.map(w => w.toLowerCase().replace(/[^\w\s]/g, '').trim()).join('|'));
    }
    
    return parts.join(' ');
}
