# Weights & Biases (wandb) Setup Guide

Weights & Biases is a free experiment tracking platform for academic research. It will help you track, visualize, and compare your RAG vendor experiments.

## Why wandb for this project?

- **Compare vendors side-by-side**: GPT-4 vs Gemini vs Claude performance
- **Track configurations**: Different chunk sizes, models, top-k values
- **Visualize metrics**: Faithfulness, relevance, latency, cost over time
- **Generate paper figures**: Export high-quality charts for publications
- **Reproducibility**: Every experiment configuration saved automatically

## Step 1: Create wandb Account

1. Go to [wandb.ai](https://wandb.ai/)
2. Sign up with your academic email (free forever!)
3. Verify your email

## Step 2: Get API Key

1. After logging in, go to [wandb.ai/authorize](https://wandb.ai/authorize)
2. Copy your API key

## Step 3: Install wandb

Already included in requirements.txt:

```bash
pip install wandb
```

## Step 4: Login to wandb

### Option A: Interactive Login (Recommended for first time)

```bash
wandb login
```

Paste your API key when prompted.

### Option B: Set Environment Variable

Add to your `.env` file:

```bash
WANDB_API_KEY=your-wandb-api-key-here
```

Or export directly:

```bash
export WANDB_API_KEY="your-wandb-api-key-here"
```

## Step 5: Update Project Configuration

Edit `config/config.yaml`:

```yaml
logging:
  level: "INFO"
  output_dir: "results/logs"
  use_wandb: true  # Enable wandb
  wandb_project: "rag-vendor-benchmark"
  wandb_entity: "your-username-or-team"  # Optional
```

Or use environment variables in `.env`:

```bash
USE_WANDB=true
WANDB_PROJECT=rag-vendor-benchmark
WANDB_ENTITY=your-username  # Optional
```

## Step 6: Verify Setup

```bash
python3 scripts/test_wandb.py
```

Expected output:
```
✓ wandb installed
✓ API key found
✓ Successfully logged in
✓ Test run created: https://wandb.ai/your-username/rag-vendor-benchmark/runs/xxxxx
```

## Usage in Experiments

### Basic Example

```python
import wandb
from src.utils.wandb_logger import WandbLogger

# Initialize experiment
logger = WandbLogger(
    project="rag-vendor-benchmark",
    experiment_name="gcp_file_search_hotpotqa",
    config={
        "dataset": "hotpotqa",
        "model": "gemini-2.5-pro",
        "chunk_size": 200,
        "overlap": 20,
        "top_k": 5
    }
)

# Log metrics during evaluation
logger.log_metrics({
    "faithfulness": 0.92,
    "answer_relevance": 0.88,
    "source_attribution": 0.85,
    "latency_ms": 1200,
    "cost_per_query": 0.05
})

# Log example predictions
logger.log_example(
    question="What is RAG?",
    predicted_answer="Retrieval Augmented Generation...",
    ground_truth="RAG stands for...",
    retrieved_docs=["doc1", "doc2"]
)

# Finish experiment
logger.finish()
```

## What Will Be Tracked

### 1. Configuration
- Dataset name
- Model name
- Chunk size and overlap
- Top-k retrieval
- All hyperparameters

### 2. Metrics
- Faithfulness score
- Answer relevance
- Source attribution accuracy
- Multi-hop correctness
- Latency (ms)
- Cost per query ($)

### 3. System Info
- Python version
- Package versions
- GPU/CPU info
- Timestamp

### 4. Examples
- Sample predictions with ground truth
- Retrieved documents
- Citation accuracy

## Visualizing Results

### View in Browser

After running experiments:
```
https://wandb.ai/your-username/rag-vendor-benchmark
```

### Key Features

1. **Runs Table**: Compare all experiments
2. **Charts**: Plot metrics over time
3. **Parallel Coordinates**: Visualize hyperparameter impact
4. **Reports**: Create shareable reports for your paper

## Example Dashboard for RAG Research

wandb will automatically create:

### Charts:
- **Faithfulness vs Cost** (scatter plot)
- **Latency distribution** (histogram)
- **Accuracy by dataset** (bar chart)
- **Model comparison** (grouped bar chart)

### Tables:
- **Best performing configurations**
- **Failed runs** (for debugging)
- **Cost analysis**

## Advanced Features

### 1. Sweeps (Hyperparameter Search)

```yaml
# sweep_config.yaml
program: src/experiments/run_experiment.py
method: grid
parameters:
  chunk_size:
    values: [100, 200, 500]
  overlap:
    values: [10, 20, 50]
  top_k:
    values: [3, 5, 10]
```

Run sweep:
```bash
wandb sweep sweep_config.yaml
wandb agent your-sweep-id
```

### 2. Artifacts (Dataset Versioning)

```python
# Save processed dataset
artifact = wandb.Artifact('ragbench-processed', type='dataset')
artifact.add_dir('data/processed')
wandb.log_artifact(artifact)

# Load in another experiment
artifact = wandb.use_artifact('ragbench-processed:latest')
artifact_dir = artifact.download()
```

### 3. Reports for Papers

Create reports with:
- Interactive charts
- Markdown text
- LaTeX equations
- Export to PDF

## Best Practices

### 1. Naming Conventions

```python
# Good experiment names
"gcp_filesearch_hotpotqa_chunk200_k5"
"openai_gpt4_pubmedqa_baseline"
"claude_sonnet_finqa_multihop"

# Bad names
"test1"
"experiment"
"final_final_v2"
```

### 2. Tagging

```python
wandb.init(
    project="rag-vendor-benchmark",
    tags=["gcp", "hotpotqa", "chunk-size-200", "baseline"]
)
```

### 3. Groups

```python
# Group related experiments
wandb.init(
    project="rag-vendor-benchmark",
    group="chunk-size-comparison",
    job_type="evaluation"
)
```

## Troubleshooting

### API Key Not Found

```bash
wandb login --relogin
```

### Cannot Create Run

Check project permissions:
```bash
wandb status
```

### Offline Mode

If no internet:
```bash
export WANDB_MODE=offline
```

Sync later:
```bash
wandb sync runs/
```

## Academic Benefits

### Free Features
- ✓ Unlimited runs
- ✓ Unlimited storage
- ✓ Team collaboration
- ✓ Public/private projects
- ✓ Report generation

### For Your Paper

1. **Reproducibility**: Share wandb link in paper
2. **Figures**: Export high-quality charts
3. **Comparisons**: Show vendor performance tables
4. **Appendix**: Link to full results

Example citation:
```
Experiment results and interactive visualizations available at:
https://wandb.ai/username/rag-vendor-benchmark
```

## Integration with This Project

All experiment runners will automatically:
1. Initialize wandb with config
2. Log metrics after each evaluation
3. Save predictions and examples
4. Generate summary reports
5. Create comparison charts

You can disable wandb anytime by setting:
```bash
USE_WANDB=false
```

## Resources

- [wandb Documentation](https://docs.wandb.ai/)
- [Academic License](https://wandb.ai/site/research)
- [Example Projects](https://wandb.ai/gallery)
- [Tutorials](https://wandb.ai/site/tutorials)

---

*Last Updated: December 2025*
