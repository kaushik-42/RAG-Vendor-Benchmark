# GCP Gemini File Search Tool API Documentation

## Overview

The Gemini API File Search Tool enables Retrieval Augmented Generation (RAG) by automatically:
- Importing and uploading documents
- Chunking documents into manageable pieces
- Indexing using vector embeddings
- Retrieving relevant chunks based on semantic search

**Official Documentation**: https://ai.google.dev/gemini-api/docs/file-search

## Key Features

### 1. Semantic Search
- Uses Gemini Embedding model for vector search
- Understands query meaning and context
- Finds relevant information even without exact keyword matches

### 2. Automatic Citations
- Responses include citations from source documents
- Accessible via `grounding_metadata` in API response
- Simplifies verification of generated answers

### 3. Multi-Format Support
- PDF, DOCX, TXT, JSON
- Common programming language files
- See full list in "Supported File Formats" section

## File Upload Process

### Method 1: Direct Upload to File Search Store
```python
# Upload directly to the store
file_search_store.upload_file(file_path)
```

### Method 2: Upload File First, Then Import
```python
# Upload file
file = genai.upload_file(path=file_path)

# Import to File Search store
file_search_store.import_file(file)
```

### File Limits
- **Maximum file size**: 100 MB per document
- **Storage limits**:
  - Free tier: 1 GB
  - Tier 3: Up to 1 TB
- **Optimal performance**: Limit each File Search store to under 20 GB

## Configuration Options

### Chunking Configuration
```python
chunk_config = {
    "max_tokens_per_chunk": 200,  # Customizable
    "overlap_tokens": 20           # Token overlap between chunks
}
```

### Metadata Filtering
- Add custom metadata to files for filtering during search
- Enables targeted retrieval based on file properties

## Supported Models

- Gemini 2.5 Pro
- Gemini 2.5 Flash
- Gemini 3 Pro
- Preview versions of these models

## Search/Retrieval Mechanism

1. **Query Processing**: User query converted to embedding
2. **Semantic Search**: Vector similarity search across indexed chunks
3. **Chunk Retrieval**: Most relevant chunks selected
4. **Context Injection**: Retrieved chunks provided as context to LLM
5. **Response Generation**: Model generates answer grounded in retrieved context

## Pricing (as of November 2025)

| Component | Cost |
|-----------|------|
| Initial embedding generation | $0.15 per 1M tokens |
| Storage | FREE |
| Query-time embeddings | FREE |

**Cost Efficiency**: Only pay for initial indexing, not for subsequent searches.

## Authentication & Setup

### 1. Obtain API Key
- Visit Google AI Studio: https://aistudio.google.com/
- Generate API key

### 2. Set Environment Variable
```bash
export GOOGLE_API_KEY="your-api-key-here"
```

### 3. Install SDK
```bash
pip install google-generativeai
```

## API Response Format

### Response Structure
```python
response = {
    "text": "Generated answer",
    "grounding_metadata": {
        "citations": [
            {
                "source": "document_name.pdf",
                "chunk_id": "chunk_123",
                "confidence": 0.95
            }
        ]
    }
}
```

### Citation Access
```python
citations = response.grounding_metadata.citations
for citation in citations:
    print(f"Source: {citation.source}")
    print(f"Chunk: {citation.chunk_id}")
```

## Limitations and Best Practices

### Limitations
- Maximum file size: 100 MB
- Optimal store size: < 20 GB for best latency
- File formats limited to supported types

### Best Practices
1. **Chunking**: Experiment with chunk size and overlap for your use case
2. **Metadata**: Use metadata filtering to narrow search scope
3. **Store Organization**: Keep related documents in same store
4. **Performance**: Monitor retrieval latency as store grows
5. **Citations**: Always verify citations in production systems

## Integration with RAGBench

For our research purposes, we will:

1. **Upload RAGBench documents** to File Search store
2. **Configure chunking** based on dataset characteristics
3. **Query using RAGBench questions**
4. **Evaluate**:
   - Faithfulness (using citations)
   - Answer relevance
   - Source attribution accuracy
   - Multi-hop reasoning capability
   - Latency
   - Cost per query

## References

- [Official Guide](https://ai.google.dev/gemini-api/docs/file-search)
- [API Reference](https://ai.google.dev/api/file-search/file-search-stores)
- [Blog Announcement](https://blog.google/technology/developers/file-search-gemini-api/)
- [Tutorial](https://www.analyticsvidhya.com/blog/2025/11/gemini-api-file-search/)

---

*Last Updated: December 2025*
