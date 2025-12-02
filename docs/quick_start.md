# Quick Start Guide

Get up and running with the RAG Vendor Benchmark in 5 steps!

## Prerequisites

✅ Python 3.9+
✅ Google API key (get from [aistudio.google.com](https://aistudio.google.com))
✅ Internet connection

## Step 1: Install Dependencies

```bash
cd RAG-Vendor-Benchmark
pip install -r requirements.txt
```

## Step 2: Set Up API Keys

Create a `.env` file:

```bash
cp .env.example .env
```

Edit `.env` and add your API key:

```bash
GOOGLE_API_KEY=your-actual-api-key-here
USE_WANDB=true
WANDB_API_KEY=your-wandb-key  # Optional
```

## Step 3: Verify Setup

Test that everything is configured correctly:

```bash
# Test GCP connection
python3 scripts/verify_gcp_setup.py

# Test wandb (optional)
python3 scripts/test_wandb.py
```

Expected output:
```
✓ All checks passed!
```

## Step 4: Run End-to-End Test

Test the complete pipeline with a small sample:

```bash
python3 scripts/test_end_to_end.py \
  --num-examples 5 \
  --max-files 10 \
  --num-queries 3
```

This will:
1. ✅ Download 5 RAGBench examples
2. ✅ Preprocess documents
3. ✅ Upload to GCP File Search
4. ✅ Create File Search store
5. ✅ Run 3 test queries
6. ✅ Show results with latency and citations

**Expected cost**: ~$0.01 (virtually free!)

## Step 5: Review Results

After the test completes, you'll see:

```
✓ ALL TESTS PASSED!

Query Results:
  - Question: "What is X?"
  - Answer: "X is..."
  - Citations: 2
  - Latency: 1200ms
```

## What's Next?

### Option A: Run Full Evaluation

Process all examples:

```bash
# Preprocess full dataset
python3 src/preprocessing/ragbench_preprocessor.py \
  --subset hotpotqa \
  --split test

# Run evaluation (coming soon)
python3 experiments/run_gcp_evaluation.py
```

### Option B: Explore the Data

```python
# In Python
from src.preprocessing.ragbench_preprocessor import RAGBenchPreprocessor

preprocessor = RAGBenchPreprocessor()
stats = preprocessor.get_statistics("hotpotqa", "test")
print(stats)
```

### Option C: Test Different Configurations

```bash
# Test different chunk sizes
python3 scripts/test_end_to_end.py --num-examples 10

# Test more queries
python3 scripts/test_end_to_end.py --num-queries 10
```

## Common Issues

### "GOOGLE_API_KEY not found"

```bash
# Check if set
echo $GOOGLE_API_KEY

# Set it
export GOOGLE_API_KEY="your-key-here"

# Or add to .env file
echo "GOOGLE_API_KEY=your-key-here" >> .env
```

### "Module not found"

```bash
# Reinstall dependencies
pip install -r requirements.txt

# Or upgrade
pip install --upgrade google-generativeai
```

### "Rate limit exceeded"

Add delays between queries:

```python
client.batch_query(
    questions=questions,
    delay_ms=1000  # 1 second delay
)
```

## Project Structure

```
RAG-Vendor-Benchmark/
├── data/
│   ├── raw/              # Downloaded RAGBench data
│   └── processed/        # Preprocessed documents
├── src/
│   ├── preprocessing/    # Data preprocessing
│   ├── retrieval/        # GCP File Search client
│   ├── evaluation/       # Metrics (coming next)
│   └── utils/            # wandb, helpers
├── scripts/
│   ├── test_end_to_end.py      # ⭐ Full pipeline test
│   ├── verify_gcp_setup.py     # Setup verification
│   └── test_wandb.py           # wandb test
├── experiments/          # Experiment runners
└── results/              # Output results
```

## Key Commands

| Command | Purpose |
|---------|---------|
| `python3 scripts/test_end_to_end.py` | Test complete pipeline |
| `python3 scripts/verify_gcp_setup.py` | Verify GCP setup |
| `python3 src/preprocessing/ragbench_preprocessor.py` | Preprocess data |
| `python3 src/retrieval/gcp_file_search.py --test` | Test File Search |

## Cost Estimation

**Phase 1 Testing (5 examples):**
- Indexing: $0.01
- Queries: FREE
- **Total: ~$0.01**

**Full Evaluation (5,557 examples):**
- Indexing: ~$2.08
- Queries: FREE
- **Total: ~$2-3**

Remember: Storage is FREE, query-time embeddings are FREE, only initial indexing costs money!

## Next Steps in This Project

Now that the pipeline works, we'll build:

1. ✅ Preprocessing ← **DONE**
2. ✅ GCP File Search integration ← **DONE**
3. ⏳ Evaluation metrics framework ← **NEXT**
4. ⏳ Full experiment runner
5. ⏳ Results analysis and visualization
6. ⏳ Cross-vendor comparison

## Getting Help

- 📖 [Full Documentation](docs/)
- 🐛 Issues? Check [troubleshooting guide](docs/troubleshooting.md)
- 💬 Questions? Open a GitHub issue

---

**Ready to evaluate RAG systems? Let's go!** 🚀
