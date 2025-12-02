# RAG Vendor Benchmark: GCP File Search Tool Evaluation

## Overview
This project evaluates GCP's new File Search Tool using the RAGBench dataset - a standardized benchmark for Retrieval-Augmented Generation systems.

## Research Objectives

### Phase 1: GCP File Search Tool Evaluation
- Test RAGBench dataset with GCP's native File Search Tool
- Evaluate performance on multi-hop reasoning, faithfulness, and attribution
- Establish baseline metrics for cross-vendor comparison

### Future Phases
- Compare with other vendor retrieval systems (OpenAI, Anthropic, etc.)
- Evaluate end-to-end RAG pipelines across vendors
- Analyze cost-performance tradeoffs

## Project Structure

```
RAG-Vendor-Benchmark/
├── data/
│   ├── raw/              # RAGBench dataset (original)
│   └── processed/        # Preprocessed data for GCP File Search
├── src/
│   ├── retrieval/        # GCP File Search integration
│   ├── evaluation/       # Metrics and evaluation framework
│   └── utils/            # Helper functions
├── experiments/          # Experiment configurations and scripts
├── results/              # Experimental results and analysis
├── docs/                 # Documentation and research notes
├── config/               # Configuration files
└── requirements.txt      # Python dependencies
```

## Evaluation Metrics

1. **Faithfulness**: Answer consistency with retrieved context
2. **Answer Relevance**: Similarity to ground-truth
3. **Source Attribution**: Correct chunk citation
4. **MultiHop Correctness**: Multi-step reasoning accuracy
5. **Latency**: Query response time
6. **Cost per Query**: Economic efficiency

## Setup

### Prerequisites
- Python 3.9+
- GCP account with Vertex AI API enabled
- GCP credentials configured

### Installation
```bash
pip install -r requirements.txt
```

### GCP Configuration
```bash
# Set up authentication
gcloud auth application-default login

# Set project
gcloud config set project YOUR_PROJECT_ID
```

## Usage

Coming soon...

## Citation

If you use this work, please cite:
```
[Citation format TBD]
```

## License

MIT License
