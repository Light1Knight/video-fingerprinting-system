# 🚀 CLOUDFLARE DEPLOYMENT GUIDE
Complete step-by-step guide to deploy your video fingerprinting system

## Prerequisites

### 1. Install Node.js
Download and install from: https://nodejs.org/
- Choose the LTS version (Long Term Support)
- This includes npm (Node Package Manager)

### 2. Create Cloudflare Account
Sign up at: https://dash.cloudflare.com/sign-up
- Free tier is perfect for getting started
- You'll need this for authentication

## Deployment Steps

### Step 1: Install Wrangler CLI
```bash
npm install -g wrangler
```

### Step 2: Login to Cloudflare
```bash
wrangler login
```
This will open your browser for authentication.

### Step 3: Create D1 Database
```bash
wrangler d1 create video-fingerprints
```

**Important**: Copy the database ID from the output and update it in `wrangler.toml`:
```toml
[[d1_databases]]
binding = "DB"
database_name = "video-fingerprints"
database_id = "paste-your-database-id-here"
```

### Step 4: Set Up Database Schema
```bash
wrangler d1 execute video-fingerprints --file=schema.sql
```

### Step 5: Deploy the API
```bash
wrangler deploy
```

### Step 6: Get Your API URL
After deployment, Wrangler will show your Worker URL:
```
https://video-fingerprinting-api.your-subdomain.workers.dev
```

## Testing Your Deployment

### Test the API
1. Update the URL in `test_cloudflare_api.py`
2. Run: `python test_cloudflare_api.py`

### Update Jellyfin Plugin
Update your plugin configuration with the new API URL.

## Expected Output

After successful deployment, you should see:
```
✅ API Health Check: Working
✅ Database Connection: Active
✅ Search Functionality: Ready
✅ Contribution System: Online
```

## Troubleshooting

### Common Issues:
1. **Database ID not found**: Make sure you copied the correct ID to wrangler.toml
2. **Permission denied**: Run `wrangler login` again
3. **Schema errors**: Check that schema.sql exists and is valid
4. **Deployment fails**: Check for syntax errors in cloudflare-worker-api.js

### Getting Help:
- Cloudflare Docs: https://developers.cloudflare.com/workers/
- Discord: https://discord.gg/cloudflaredev

## Next Steps

1. **Test everything** with the test script
2. **Update your Jellyfin plugin** with the new API URL
3. **Share your plugin** with the Jellyfin community
4. **Monitor usage** through Cloudflare dashboard
5. **Scale up** as your user base grows

## Cost Monitoring

- **Free Tier**: 100K requests/day, 10GB storage
- **Monitor usage** in Cloudflare dashboard
- **Upgrade** only when you exceed free limits

Your video fingerprinting system will be:
🌍 **Globally distributed**
⚡ **Lightning fast**
💰 **Cost effective**
🛡️ **Enterprise reliable**

Ready to revolutionize video identification! 🎬✨
