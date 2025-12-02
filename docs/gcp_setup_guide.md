# GCP Setup Guide for File Search Tool

This guide walks you through setting up Google Cloud Platform (GCP) authentication and the Gemini API for the RAG Vendor Benchmark project.

## Prerequisites

- Google Cloud Platform account
- Python 3.9 or higher
- pip package manager

## Step 1: Install Required Packages

```bash
pip install google-generativeai google-cloud-aiplatform google-auth
```

## Step 2: Get Gemini API Key

### Option A: Using Google AI Studio (Recommended for this project)

1. Go to [Google AI Studio](https://aistudio.google.com/)
2. Click "Get API Key" in the left sidebar
3. Create a new API key or use an existing one
4. Copy the API key

### Option B: Using Google Cloud Console

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project or select an existing one
3. Enable the Generative Language API
4. Go to "APIs & Services" > "Credentials"
5. Create a new API key

## Step 3: Set Up Environment Variables

### Option A: Create `.env` file (Recommended)

Create a `.env` file in the project root:

```bash
# In RAG-Vendor-Benchmark directory
cat > .env << EOF
GOOGLE_API_KEY=your-api-key-here
GCP_PROJECT_ID=your-project-id
GCP_LOCATION=us-central1
EOF
```

### Option B: Export in shell

```bash
export GOOGLE_API_KEY="your-api-key-here"
export GCP_PROJECT_ID="your-project-id"
export GCP_LOCATION="us-central1"
```

### Option C: Add to shell profile

Add to `~/.bashrc` or `~/.zshrc`:

```bash
echo 'export GOOGLE_API_KEY="your-api-key-here"' >> ~/.bashrc
source ~/.bashrc
```

## Step 4: Verify Installation

Run the verification script:

```bash
python3 scripts/verify_gcp_setup.py
```

Expected output:
```
✓ Google AI SDK installed
✓ API key found
✓ Successfully authenticated with Gemini API
✓ File Search Tool is available
✓ Setup complete!
```

## Step 5: Test File Search Tool

Run a simple test:

```python
import google.generativeai as genai
import os

# Configure API
genai.configure(api_key=os.environ.get('GOOGLE_API_KEY'))

# List available models
print("Available models:")
for model in genai.list_models():
    if 'generateContent' in model.supported_generation_methods:
        print(f"  - {model.name}")
```

## Project Configuration

Update `config/config.yaml` with your GCP settings:

```yaml
gcp:
  project_id: "your-project-id"
  location: "us-central1"
  api_key_env: "GOOGLE_API_KEY"

gemini:
  model_name: "gemini-2.0-flash-exp"  # or gemini-2.5-pro
  temperature: 0.0  # For consistent evaluation
  top_p: 1.0
  top_k: 40
```

## API Quotas and Limits

### Free Tier
- **Requests**: 1,500 requests per day
- **Tokens**: 1 million tokens per day
- **Storage**: 1 GB for File Search

### Paid Tier
- **Requests**: Higher limits (see pricing page)
- **Tokens**: 4 million tokens per minute
- **Storage**: Up to 1 TB

### Rate Limiting Best Practices

1. **Implement exponential backoff**:
```python
import time
from google.api_core import retry

@retry.Retry(predicate=retry.if_exception_type(Exception))
def call_gemini_api():
    # Your API call here
    pass
```

2. **Track usage**:
   - Monitor requests in Google Cloud Console
   - Log API calls in your experiments

3. **Batch processing**:
   - Process RAGBench examples in batches
   - Add delays between batches if hitting rate limits

## Troubleshooting

### API Key Not Found

```bash
# Check if environment variable is set
echo $GOOGLE_API_KEY

# If empty, set it again
export GOOGLE_API_KEY="your-api-key-here"
```

### Permission Denied

```bash
# Ensure API is enabled
gcloud services enable generativelanguage.googleapis.com

# Check project permissions
gcloud projects get-iam-policy $GCP_PROJECT_ID
```

### Module Import Errors

```bash
# Reinstall packages
pip install --upgrade google-generativeai google-cloud-aiplatform
```

### File Upload Fails

1. Check file size (max 100 MB)
2. Verify file format is supported
3. Check storage quota

## Security Best Practices

1. **Never commit API keys to Git**:
   - .env is in .gitignore
   - Use environment variables only

2. **Rotate keys regularly**:
   - Create new keys every 90 days
   - Delete old keys from GCP console

3. **Restrict API key**:
   - In GCP Console, restrict key to specific IPs
   - Limit to Generative Language API only

4. **Monitor usage**:
   - Set up billing alerts
   - Review API logs regularly

## Cost Estimation for RAGBench Evaluation

Based on current pricing ($0.15 per 1M tokens for indexing):

### Test Split (5,557 examples)

**Indexing Cost**:
- Avg document: ~500 tokens
- Avg documents per example: 5
- Total tokens: 5,557 × 5 × 500 = ~13.9M tokens
- Cost: ~$2.08

**Query Cost** (FREE):
- Query-time embeddings are free
- Only pay for generation tokens

**Total Estimated Cost**: ~$2-5 for initial Phase 1 evaluation

## Next Steps

Once setup is complete:
1. Run `python3 src/retrieval/test_file_search.py` to verify File Search Tool
2. Proceed with data preprocessing pipeline
3. Start RAGBench evaluation experiments

## Resources

- [Gemini API Documentation](https://ai.google.dev/docs)
- [File Search Guide](https://ai.google.dev/gemini-api/docs/file-search)
- [Pricing](https://ai.google.dev/pricing)
- [Quotas and Limits](https://ai.google.dev/gemini-api/docs/quota)

---

*Last Updated: December 2025*
