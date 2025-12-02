# RAGBench Dataset Documentation

## Overview

RAGBench is a large-scale benchmark dataset containing approximately 100,000 examples for evaluating Retrieval-Augmented Generation (RAG) systems across diverse domains and task types.

**Source**: https://huggingface.co/datasets/rungalileo/ragbench
**GitHub**: https://github.com/rungalileo/ragbench
**License**: CC-BY-4.0
**Paper**: [RAGBench: Explainable Benchmark for Retrieval-Augmented Generation Systems](https://arxiv.org/html/2407.11005v1)

## Dataset Structure

### 12 Domain-Specific Subsets

| Subset | Domain | Description |
|--------|--------|-------------|
| `hotpotqa` | General Knowledge | Multi-hop reasoning questions |
| `msmarco` | Web Search | Passage retrieval and ranking |
| `covidqa` | Healthcare | COVID-19 related questions |
| `pubmedqa` | Biomedical | Medical literature QA |
| `finqa` | Finance | Financial document QA |
| `tatqa` | Finance | Table-and-text QA |
| `expertqa` | Expert Knowledge | Domain expert responses |
| `techqa` | Technical | Technical support questions |
| `cuad` | Legal | Contract understanding |
| `emanual` | Technical | Product manuals |
| `delucionqa` | General | Decontextualized questions |
| `hagrid` | Conversational | Attributed information-seeking |

### Data Splits

Each subset contains three splits:
- **Train**: For fine-tuning or few-shot examples
- **Validation**: For hyperparameter tuning
- **Test**: For final evaluation

### Data Format

- **Format**: Parquet files
- **Total Examples**: ~100,000 across all subsets
- **Fields per Example**:
  - `id`: Unique identifier
  - `question`: The query/question
  - `documents`: Retrieved context passages
  - `response`: Ground-truth or model-generated answer
  - `generation_model_name`: Model used for generation
  - `annotating_model_name`: Model used for annotation
  - **Evaluation Metrics**:
    - Sentence-level support information
    - Relevance scores
    - Groundedness scores
    - Faithfulness metrics
    - Attribution data

## Task Types Covered

1. **Multi-hop Reasoning** (hotpotqa, covidqa)
   - Questions requiring information from multiple passages
   - Tests complex reasoning abilities

2. **Faithfulness/Grounding** (All subsets)
   - Answer must be supported by retrieved context
   - Evaluates hallucination resistance

3. **Source Attribution** (hagrid, expertqa)
   - Model must cite correct sources
   - Critical for enterprise applications

4. **Domain-Specific QA** (finqa, tatqa, cuad, pubmedqa)
   - Specialized knowledge domains
   - Tests model expertise in specific fields

5. **Adversarial/Noisy Retrieval** (delucionqa)
   - Distractors and irrelevant context
   - Tests robustness

## Loading the Dataset

### Option 1: Load All Subsets
```python
from datasets import load_dataset

# Load all subsets
ragbench = load_dataset("rungalileo/ragbench")
```

### Option 2: Load Specific Subset
```python
# Load specific subset with all splits
hotpotqa = load_dataset("rungalileo/ragbench", "hotpotqa")

# Access splits
train_data = hotpotqa["train"]
val_data = hotpotqa["validation"]
test_data = hotpotqa["test"]
```

### Option 3: Load Specific Split
```python
# Load only test split of a subset
test_data = load_dataset("rungalileo/ragbench", "hotpotqa", split="test")
```

## Example Record Structure

```python
{
    "id": "5a8b57f25542995d1e6f1371",
    "question": "What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?",
    "documents": [
        "Document 1: Shirley Temple... served as U.S. Ambassador...",
        "Document 2: Kiss and Tell (1945 film)... Corliss Archer portrayed by Shirley Temple..."
    ],
    "response": "U.S. Ambassador to Ghana and Czechoslovakia",
    "generation_model_name": "gpt-4",
    "annotating_model_name": "gpt-4",
    "faithfulness_score": 0.95,
    "relevance_score": 0.92,
    "attribution": [
        {"document_id": 0, "sentence_id": 2},
        {"document_id": 1, "sentence_id": 0}
    ]
}
```

## Relevance to GCP File Search Evaluation

### Why RAGBench is Ideal for Our Study

1. **Standardized Benchmark**: Enables fair comparison across systems
2. **Diverse Domains**: Tests generalization across industries
3. **Built-in Evaluation**: Includes ground-truth and metrics
4. **Multi-hop Tasks**: Tests retrieval and reasoning capabilities
5. **Attribution Data**: Perfect for evaluating citation accuracy

### Our Evaluation Focus

For Phase 1 (GCP File Search Tool), we will prioritize:

1. **Primary Subsets**:
   - `hotpotqa`: Multi-hop reasoning
   - `pubmedqa`: Healthcare (relevant to your PA work)
   - `finqa`: Structured documents
   - `msmarco`: General retrieval

2. **Evaluation Metrics**:
   - Faithfulness (using RAGBench annotations)
   - Answer relevance (against ground-truth)
   - Source attribution accuracy
   - Multi-hop correctness
   - Retrieval latency
   - Cost per query

3. **Experimental Variables**:
   - Chunk size (100, 200, 500 tokens)
   - Overlap (10, 20, 50 tokens)
   - Top-k retrieved (3, 5, 10)
   - Gemini model version (2.5 Pro vs Flash)

## References

- **Dataset**: https://huggingface.co/datasets/rungalileo/ragbench
- **GitHub**: https://github.com/rungalileo/ragbench
- **Paper**: https://arxiv.org/html/2407.11005v1
- **Alternative Datasets**:
  - vectara/open_ragbench
  - golaxy/rag-bench

---

*Last Updated: December 2025*
