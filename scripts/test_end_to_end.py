"""
End-to-end test of the RAG evaluation pipeline.

This script tests the complete workflow:
1. Preprocess RAGBench data
2. Upload to GCP File Search
3. Query and evaluate

Run with a small sample before scaling to full dataset.
"""

import os
import sys
import json
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv(project_root / '.env')

from src.preprocessing.ragbench_preprocessor import RAGBenchPreprocessor
from src.retrieval.gcp_file_search import GCPFileSearchClient


def test_preprocessing(num_examples: int = 5):
    """Test data preprocessing.

    Args:
        num_examples: Number of examples to process

    Returns:
        Path to processed data directory
    """
    print("="*80)
    print("STEP 1: Testing Data Preprocessing")
    print("="*80)

    preprocessor = RAGBenchPreprocessor(
        output_dir="data/processed_test",
        format="txt"
    )

    # Process a small sample
    metadata = preprocessor.process_subset(
        subset_name="hotpotqa",
        split="test",
        max_examples=num_examples
    )

    # Create corpus file
    corpus_file = preprocessor.create_corpus_file(
        subset_name="hotpotqa",
        split="test"
    )

    # Print statistics
    stats = preprocessor.get_statistics("hotpotqa", "test")
    print("\nStatistics:")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")

    print(f"\n✓ Preprocessing test passed!")
    print(f"  Processed: {metadata['num_examples']} examples")
    print(f"  Documents: {metadata['num_documents']} files")
    print(f"  Output: data/processed_test/hotpotqa/test/")

    return Path("data/processed_test/hotpotqa/test")


def test_file_upload(data_dir: Path, max_files: int = 10):
    """Test file upload to GCP.

    Args:
        data_dir: Directory with processed files
        max_files: Maximum files to upload

    Returns:
        GCPFileSearchClient instance and data directory
    """
    print("\n" + "="*80)
    print("STEP 2: Testing Client Initialization")
    print("="*80)

    # Check API key
    if not os.environ.get('GOOGLE_API_KEY'):
        print("✗ GOOGLE_API_KEY not set!")
        print("\nPlease set your API key:")
        print("  export GOOGLE_API_KEY='your-key-here'")
        print("\nOr add to .env file:")
        print("  echo 'GOOGLE_API_KEY=your-key-here' > .env")
        return None

    try:
        # Create client
        client = GCPFileSearchClient()
        print("✓ Client initialized")

        # Check documents directory exists
        doc_dir = data_dir / "documents"

        if not doc_dir.exists():
            print(f"✗ Documents directory not found: {doc_dir}")
            return None

        print(f"✓ Found documents directory: {doc_dir}")
        print(f"  Files to upload: {len(list(doc_dir.glob('*.txt'))[:max_files])}")

        return client, doc_dir, max_files

    except Exception as e:
        print(f"\n✗ Client initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_file_search_store(client, doc_dir, max_files):
    """Test creating File Search store and uploading files.

    Args:
        client: GCPFileSearchClient instance
        doc_dir: Directory with documents
        max_files: Maximum number of files to upload

    Returns:
        True if successful
    """
    print("\n" + "="*80)
    print("STEP 3: Testing File Search Store & Upload")
    print("="*80)

    try:
        # Create store
        store_name = "ragbench-test-store"
        client.create_file_search_store(
            store_name=store_name,
            display_name="RAGBench Test Store"
        )

        # Upload files directly to store
        uploaded_files = client.upload_directory(
            directory_path=str(doc_dir),
            pattern="*.txt",
            max_files=max_files
        )

        # Get store info
        store_info = client.get_store_info()
        print(f"\nStore Information:")
        for key, value in store_info.items():
            print(f"  {key}: {value}")

        print(f"\n✓ File Search store test passed!")
        print(f"  Uploaded: {len(uploaded_files)} files to store")
        return True

    except Exception as e:
        print(f"\n✗ File Search store test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_queries(client, data_dir: Path, num_queries: int = 3):
    """Test querying File Search store.

    Args:
        client: GCPFileSearchClient instance
        data_dir: Directory with processed data
        num_queries: Number of queries to test

    Returns:
        List of query results
    """
    print("\n" + "="*80)
    print("STEP 4: Testing Queries")
    print("="*80)

    try:
        # Load questions from metadata
        metadata_file = data_dir / "metadata.json"

        with open(metadata_file, 'r') as f:
            metadata = json.load(f)

        # Get first N questions
        questions = [
            ex['question']
            for ex in metadata['examples'][:num_queries]
        ]

        print(f"Testing {len(questions)} queries...\n")

        # Query each question
        results = []
        for idx, question in enumerate(questions):
            print(f"Query {idx + 1}/{len(questions)}:")
            print(f"  Question: {question[:80]}...")

            result = client.query(
                question=question,
                max_results=5
            )

            print(f"  Answer: {result['answer'][:100]}...")
            print(f"  Citations: {result['num_citations']}")
            print(f"  Latency: {result['latency_ms']:.0f}ms")
            print()

            results.append(result)

        print(f"✓ Query test passed!")
        print(f"  Completed: {len(results)} queries")
        print(f"  Avg latency: {sum(r['latency_ms'] for r in results) / len(results):.0f}ms")

        return results

    except Exception as e:
        print(f"\n✗ Query test failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def cleanup(client):
    """Clean up test resources.

    Args:
        client: GCPFileSearchClient instance
    """
    print("\n" + "="*80)
    print("CLEANUP")
    print("="*80)

    if client and client.file_search_store:
        response = input("Delete test File Search store? (y/n): ")
        if response.lower() == 'y':
            client.delete_store()
            print("✓ Test store deleted")
        else:
            print("⚠ Test store kept (remember to delete manually)")


def main():
    """Run end-to-end test."""
    import argparse

    parser = argparse.ArgumentParser(
        description="End-to-end test of RAG evaluation pipeline"
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=5,
        help="Number of examples to process (default: 5)"
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=10,
        help="Maximum files to upload (default: 10)"
    )
    parser.add_argument(
        "--num-queries",
        type=int,
        default=3,
        help="Number of queries to test (default: 3)"
    )
    parser.add_argument(
        "--skip-preprocessing",
        action="store_true",
        help="Skip preprocessing (use existing processed data)"
    )
    parser.add_argument(
        "--skip-cleanup",
        action="store_true",
        help="Skip cleanup (keep test store)"
    )

    args = parser.parse_args()

    print("\n" + "="*80)
    print("RAG VENDOR BENCHMARK - END-TO-END TEST")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Examples: {args.num_examples}")
    print(f"  Files: {args.max_files}")
    print(f"  Queries: {args.num_queries}")
    print()

    # Step 1: Preprocessing
    if not args.skip_preprocessing:
        data_dir = test_preprocessing(num_examples=args.num_examples)
    else:
        data_dir = Path("data/processed_test/hotpotqa/test")
        print("⚠ Skipping preprocessing, using existing data")

    if not data_dir or not data_dir.exists():
        print("\n❌ Test failed at preprocessing stage")
        return 1

    # Step 2: Initialize client
    result = test_file_upload(data_dir, max_files=args.max_files)

    if result is None:
        print("\n❌ Test failed at client initialization stage")
        print("\n💡 Make sure GOOGLE_API_KEY is set:")
        print("   export GOOGLE_API_KEY='your-key-here'")
        return 1

    client, doc_dir, max_files = result

    # Step 3: Create File Search store and upload files
    success = test_file_search_store(client, doc_dir, max_files)

    if not success:
        print("\n❌ Test failed at File Search store creation")
        return 1

    # Step 4: Test queries
    results = test_queries(client, data_dir, num_queries=args.num_queries)

    if results is None:
        print("\n❌ Test failed at query stage")
        return 1

    # Cleanup
    if not args.skip_cleanup:
        cleanup(client)

    # Final summary
    print("\n" + "="*80)
    print("✓ ALL TESTS PASSED!")
    print("="*80)
    print("\nYou're ready to run full-scale experiments!")
    print("\nNext steps:")
    print("  1. Review test results above")
    print("  2. Check costs in GCP console")
    print("  3. Run full evaluation with all examples")
    print("  4. Compare with other vendors (OpenAI, Anthropic, etc.)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
