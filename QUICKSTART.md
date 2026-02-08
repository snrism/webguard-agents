# Quick Start Guide - Running WebGuard

This guide will help you get WebGuard running quickly.

## Prerequisites

1. **Python 3.9+** installed
2. **Google Cloud Project** with APIs enabled
3. **ScraperAPI key** (free tier available)

## Step 1: Set Up Virtual Environment (Recommended)

**Important:** Use a virtual environment to avoid dependency conflicts with other packages.

```bash
# Create virtual environment
python3 -m venv venv

# Activate it
source venv/bin/activate  # On macOS/Linux
# OR
venv\Scripts\activate  # On Windows

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

**Note:** If you see dependency conflicts, it's because your global Python environment has packages (e.g., langchain, streamlit) that conflict with WebGuard's Google Cloud dependencies. The virtual environment isolates WebGuard's dependencies and resolves this.

## Step 2: Set Up Google Cloud Credentials

### Option A: Service Account (Recommended)

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Navigate to **IAM & Admin** > **Service Accounts**
3. Create a new service account or use existing one
4. Download the JSON key file
5. Set environment variable:

```bash
export GOOGLE_SERVICE_ACCOUNT_KEY="/path/to/your/service-account-key.json"
```

### Option B: User Credentials (For Testing)

```bash
gcloud auth application-default login
```

## Step 3: Enable Required APIs

```bash
# Enable required Google Cloud APIs
gcloud services enable language.googleapis.com --project=YOUR_PROJECT_ID
gcloud services enable vision.googleapis.com --project=YOUR_PROJECT_ID
```

## Step 4: Get ScraperAPI Key

1. Sign up at [ScraperAPI](https://dashboard.scraperapi.com) (free tier available)
2. Get your API key from the dashboard

## Step 5: Configure Environment Variables

Set your project ID and ScraperAPI key as environment variables:

```bash
export GCP_PROJECT_ID="your-gcp-project-id"
export SCRAPER_API_KEY="your-scraperapi-key"
```

Or copy `config.example.py` to `config.py` and edit the fallback values.

## Step 6: Run WebGuard

### Basic Usage

```bash
python main.py https://example.com
```

### With Options

```bash
# Skip image analysis
python main.py https://example.com --no-images

# Skip text analysis
python main.py https://example.com --no-text

# Enable video analysis (placeholder)
python main.py https://example.com --video
```

## Expected Output

You should see output like:

```
Initializing agents...

============================================================
Analyzing content from: https://example.com
============================================================

============================================================
ANALYSIS RESULTS
============================================================

📄 Content Extracted:
   - Text length: 1234 characters
   - Images found: 5

🤖 Agent Analysis Results:

   📝 Text Agent:
      Safe: True
      Recommendation: Content appears safe for children...

   🖼️  Image Agent:
      Safe: True
      Images analyzed: 5

============================================================
🎯 FINAL ASSESSMENT
============================================================

   Safety Status: True
   Risk Level: LOW

   Recommendation:
   ✅ SAFE FOR CHILDREN
   All content analysis indicates this URL is safe for children...
```

## Troubleshooting

### Error: "GCP_PROJECT_ID must be set"
- Make sure you've set `GCP_PROJECT_ID` in `config.py`

### Error: "GOOGLE_SERVICE_ACCOUNT_KEY environment variable is not set"
- Set the environment variable: `export GOOGLE_SERVICE_ACCOUNT_KEY="/path/to/key.json"`
- Or use `gcloud auth application-default login`

### Error: "Failed to fetch content"
- Check your ScraperAPI key is correct
- Verify the URL is accessible
- Check your internet connection

### Error: "Unable to connect to LanguageService"
- Make sure Language API is enabled: `gcloud services enable language.googleapis.com`
- Verify your service account has the correct permissions
- Check your GCP_PROJECT_ID is correct

### Error: "Caller does not have required permission"
- Grant `Service Usage Consumer` role to your service account/user
- Verify your `GCP_PROJECT_ID` is set to your actual project (not a default)
- Ensure APIs are enabled: `gcloud services list --enabled --project=YOUR_PROJECT_ID`

### Import Errors
```bash
# Make sure venv is activated, then reinstall
source venv/bin/activate
pip install -r requirements.txt --upgrade
```

## Test with a Simple URL

Try running with a well-known safe site:

```bash
python main.py https://www.wikipedia.org
```

## Next Steps

- Read `README.md` for more details
- Check `docs/ARCHITECTURE.md` for system architecture
- Check `docs/A2A_SETUP.md` for A2A protocol setup
- Run evaluations: `python run_evals.py`
