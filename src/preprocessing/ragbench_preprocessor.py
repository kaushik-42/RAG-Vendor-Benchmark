"""
Preprocess RAGBench dataset for GCP File Search Tool.

This module converts RAGBench documents into a format suitable for
uploading to GCP's File Search Tool.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from datasets import load_dataset
import hashlib


class RAGBenchPreprocessor:
    """Preprocess RAGBench dataset for GCP File Search."""

    def __init__(
        self,
        output_dir: str = "data/processed",
        format: str = "txt"
    ):
        """Initialize preprocessor.

        Args:
            output_dir: Directory to save processed files
            format: Output format ('txt', 'json', 'jsonl')
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.format = format

        # Metadata tracking
        self.metadata = {}

    def process_subset(
        self,
        subset_name: str,
        split: str = "test",
        max_examples: Optional[int] = None
    ) -> Dict[str, Any]:
        """Process a RAGBench subset.

        Args:
            subset_name: Name of subset (e.g., 'hotpotqa')
            split: Which split to process ('train', 'validation', 'test')
            max_examples: Maximum number of examples to process (None = all)

        Returns:
            Dictionary with processing statistics
        """
        print(f"\nProcessing {subset_name} ({split} split)...")

        # Load dataset
        dataset = load_dataset(
            "galileo-ai/ragbench",
            subset_name,
            split=split
        )

        if max_examples:
            dataset = dataset.select(range(min(max_examples, len(dataset))))

        # Create subset output directory
        subset_dir = self.output_dir / subset_name / split
        subset_dir.mkdir(parents=True, exist_ok=True)

        # Process each example
        processed_examples = []
        doc_files = []

        for idx, example in enumerate(dataset):
            result = self._process_example(
                example,
                example_id=idx,
                subset_name=subset_name,
                output_dir=subset_dir
            )
            processed_examples.append(result['metadata'])
            doc_files.extend(result['files'])

            if (idx + 1) % 100 == 0:
                print(f"  Processed {idx + 1}/{len(dataset)} examples")

        # Save metadata
        metadata_file = subset_dir / "metadata.json"
        metadata = {
            "subset": subset_name,
            "split": split,
            "num_examples": len(processed_examples),
            "num_documents": len(doc_files),
            "examples": processed_examples
        }

        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"✓ Processed {len(processed_examples)} examples")
        print(f"✓ Created {len(doc_files)} document files")
        print(f"✓ Metadata saved to {metadata_file}")

        return metadata

    def _process_example(
        self,
        example: Dict[str, Any],
        example_id: int,
        subset_name: str,
        output_dir: Path
    ) -> Dict[str, Any]:
        """Process a single example.

        Args:
            example: RAGBench example dictionary
            example_id: Numerical ID for this example
            subset_name: Name of the subset
            output_dir: Output directory for files

        Returns:
            Dictionary with metadata and file paths
        """
        # Extract fields
        question_id = example.get('id', f"{subset_name}_{example_id}")
        question = example['question']
        documents = example['documents']
        response = example.get('response', '')

        # Create document files
        doc_files = []
        doc_metadata = []

        for doc_idx, doc_text in enumerate(documents):
            # Generate unique document ID
            doc_id = self._generate_doc_id(question_id, doc_idx, doc_text)

            # Create filename
            filename = f"{question_id}_doc{doc_idx}_{doc_id}.{self.format}"
            filepath = output_dir / "documents" / filename
            filepath.parent.mkdir(exist_ok=True)

            # Save document
            self._save_document(filepath, doc_text, doc_id, question_id)

            doc_files.append(str(filepath))
            doc_metadata.append({
                "doc_id": doc_id,
                "doc_index": doc_idx,
                "filepath": str(filepath.relative_to(self.output_dir)),
                "length": len(doc_text)
            })

        # Save question metadata
        question_metadata = {
            "question_id": question_id,
            "example_id": example_id,
            "question": question,
            "response": response,
            "num_documents": len(documents),
            "documents": doc_metadata,
            # Preserve original RAGBench annotations
            "annotations": {
                "adherence_score": example.get('adherence_score'),
                "relevance_score": example.get('relevance_score'),
                "utilization_score": example.get('utilization_score'),
                "completeness_score": example.get('completeness_score'),
            }
        }

        # Save question file
        question_file = output_dir / "questions" / f"{question_id}.json"
        question_file.parent.mkdir(exist_ok=True)

        with open(question_file, 'w') as f:
            json.dump(question_metadata, f, indent=2)

        return {
            "metadata": question_metadata,
            "files": doc_files
        }

    def _generate_doc_id(
        self,
        question_id: str,
        doc_idx: int,
        doc_text: str
    ) -> str:
        """Generate unique document ID.

        Args:
            question_id: Question identifier
            doc_idx: Document index
            doc_text: Document text

        Returns:
            Unique document ID
        """
        # Use hash of content for uniqueness
        content_hash = hashlib.md5(doc_text.encode()).hexdigest()[:8]
        return f"{content_hash}"

    def _save_document(
        self,
        filepath: Path,
        content: str,
        doc_id: str,
        question_id: str
    ):
        """Save document to file.

        Args:
            filepath: Path to save file
            content: Document content
            doc_id: Document ID
            question_id: Associated question ID
        """
        if self.format == "txt":
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)

        elif self.format == "json":
            doc_data = {
                "doc_id": doc_id,
                "question_id": question_id,
                "content": content
            }
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(doc_data, f, indent=2)

        elif self.format == "jsonl":
            doc_data = {
                "doc_id": doc_id,
                "question_id": question_id,
                "content": content
            }
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(json.dumps(doc_data) + '\n')

    def create_corpus_file(
        self,
        subset_name: str,
        split: str = "test",
        output_filename: str = None
    ) -> Path:
        """Create a single corpus file with all documents.

        This is an alternative format where all documents are in one file,
        which can be more efficient for GCP File Search.

        Args:
            subset_name: Name of subset
            split: Which split
            output_filename: Output filename (auto-generated if None)

        Returns:
            Path to corpus file
        """
        subset_dir = self.output_dir / subset_name / split

        if output_filename is None:
            output_filename = f"{subset_name}_{split}_corpus.jsonl"

        corpus_file = subset_dir / output_filename

        # Load metadata
        metadata_file = subset_dir / "metadata.json"
        if not metadata_file.exists():
            raise FileNotFoundError(
                f"Metadata not found. Run process_subset() first."
            )

        with open(metadata_file, 'r') as f:
            metadata = json.load(f)

        # Create corpus file
        with open(corpus_file, 'w', encoding='utf-8') as out_f:
            for example in metadata['examples']:
                for doc in example['documents']:
                    # Read document content
                    doc_path = self.output_dir / doc['filepath']
                    with open(doc_path, 'r', encoding='utf-8') as doc_f:
                        content = doc_f.read()

                    # Write to corpus
                    corpus_entry = {
                        "doc_id": doc['doc_id'],
                        "question_id": example['question_id'],
                        "content": content
                    }
                    out_f.write(json.dumps(corpus_entry) + '\n')

        print(f"✓ Created corpus file: {corpus_file}")
        return corpus_file

    def get_statistics(self, subset_name: str, split: str = "test") -> Dict:
        """Get statistics about processed data.

        Args:
            subset_name: Name of subset
            split: Which split

        Returns:
            Dictionary with statistics
        """
        metadata_file = self.output_dir / subset_name / split / "metadata.json"

        if not metadata_file.exists():
            raise FileNotFoundError("Metadata not found. Run process_subset() first.")

        with open(metadata_file, 'r') as f:
            metadata = json.load(f)

        # Calculate statistics
        total_docs = sum(ex['num_documents'] for ex in metadata['examples'])
        avg_docs_per_question = total_docs / len(metadata['examples'])

        doc_lengths = []
        for example in metadata['examples']:
            for doc in example['documents']:
                doc_lengths.append(doc['length'])

        stats = {
            "subset": subset_name,
            "split": split,
            "num_examples": metadata['num_examples'],
            "num_documents": total_docs,
            "avg_docs_per_question": avg_docs_per_question,
            "avg_doc_length": sum(doc_lengths) / len(doc_lengths),
            "min_doc_length": min(doc_lengths),
            "max_doc_length": max(doc_lengths),
        }

        return stats


def main():
    """Main preprocessing script."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Preprocess RAGBench for GCP File Search"
    )
    parser.add_argument(
        "--subset",
        type=str,
        default="hotpotqa",
        help="RAGBench subset to process"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split (train/validation/test)"
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Maximum number of examples to process"
    )
    parser.add_argument(
        "--format",
        type=str,
        default="txt",
        choices=["txt", "json", "jsonl"],
        help="Output format"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed",
        help="Output directory"
    )

    args = parser.parse_args()

    # Create preprocessor
    preprocessor = RAGBenchPreprocessor(
        output_dir=args.output_dir,
        format=args.format
    )

    # Process subset
    metadata = preprocessor.process_subset(
        subset_name=args.subset,
        split=args.split,
        max_examples=args.max_examples
    )

    # Create corpus file
    corpus_file = preprocessor.create_corpus_file(
        subset_name=args.subset,
        split=args.split
    )

    # Print statistics
    print("\n" + "="*80)
    print("PROCESSING COMPLETE")
    print("="*80)

    stats = preprocessor.get_statistics(args.subset, args.split)
    for key, value in stats.items():
        print(f"{key}: {value}")

    print(f"\nCorpus file: {corpus_file}")


if __name__ == "__main__":
    main()
