# Cloudflare D1 Database Setup

## 1. Install Wrangler CLI
```bash
npm install -g wrangler
```

## 2. Login to Cloudflare
```bash
wrangler login
```

## 3. Create D1 Database
```bash
wrangler d1 create video-fingerprints
```

## 4. Copy the database ID to wrangler.toml
After creating the database, copy the database_id from the output to your wrangler.toml file.

## 5. Create Database Schema
```bash
wrangler d1 execute video-fingerprints --file=schema.sql
```

## 6. Deploy the Worker
```bash
wrangler deploy
```

## 7. Test the API
Your API will be available at:
- `https://video-fingerprinting-api.your-subdomain.workers.dev`

## API Endpoints:

### Health Check
```
GET /health
```

### Search Fingerprints
```
POST /search
Content-Type: application/json

{
  "fingerprint_code": "ABC123..."
}
```

### Contribute Fingerprint
```
POST /contribute
Content-Type: application/json

{
  "fingerprint_code": "ABC123...",
  "title": "Movie Title",
  "year": 2023,
  "duration_minutes": 120,
  "content_type": "movie",
  "contributor_hash": "anonymous-hash"
}
```

### Get Statistics
```
GET /stats
```

## Cost Estimation:
- **Free tier**: 100K reads, 50K writes per day
- **Paid**: $0.50 per million reads, $1.00 per million writes
- **Storage**: 10GB included
- **Most community databases will run on free tier!**

## Scaling:
- Single database handles up to 10M fingerprints (257MB)
- For larger scale, partition by fingerprint prefix
- Use Workers KV for caching hot fingerprints

## Security:
- CORS enabled for web access
- Rate limiting via Cloudflare
- Optional API key authentication for admin functions
- Anonymous contributor tracking
