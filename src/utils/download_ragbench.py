"""
Download and explore RAGBench dataset.

This script downloads the RAGBench dataset from Hugging Face and provides
basic statistics about each subset.
"""

import os
from pathlib import Path
from datasets import load_dataset
import pandas as pd
from typing import Dict, List
import json


class RAGBenchDownloader:
    """Download and manage RAGBench dataset."""

    SUBSETS = [
        "hotpotqa",
        "msmarco",
        "covidqa",
        "pubmedqa",
        "finqa",
        "tatqa",
        "expertqa",
        "techqa",
        "cuad",
        "emanual",
        "delucionqa",
        "hagrid"
    ]

    def __init__(self, data_dir: str = "data/raw"):
        """Initialize downloader.

        Args:
            data_dir: Directory to save raw data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def download_subset(self, subset_name: str, split: str = None) -> Dict:
        """Download a specific subset of RAGBench.

        Args:
            subset_name: Name of the subset (e.g., 'hotpotqa')
            split: Specific split to download ('train', 'validation', 'test')
                  If None, downloads all splits

        Returns:
            Dictionary containing the dataset splits
        """
        print(f"Downloading {subset_name}...")

        if split:
            dataset = load_dataset(
                "rungalileo/ragbench",
                subset_name,
                split=split
            )
            return {split: dataset}
        else:
            dataset = load_dataset("rungalileo/ragbench", subset_name)
            return dataset

    def download_all_subsets(self, split: str = "test") -> Dict:
        """Download all RAGBench subsets.

        Args:
            split: Which split to download ('train', 'validation', 'test')

        Returns:
            Dictionary mapping subset names to datasets
        """
        datasets = {}
        for subset in self.SUBSETS:
            try:
                datasets[subset] = self.download_subset(subset, split=split)
                print(f"✓ Downloaded {subset}")
            except Exception as e:
                print(f"✗ Failed to download {subset}: {e}")

        return datasets

    def get_dataset_statistics(self, dataset) -> Dict:
        """Get statistics about a dataset.

        Args:
            dataset: HuggingFace dataset object

        Returns:
            Dictionary with statistics
        """
        stats = {
            "num_examples": len(dataset),
            "columns": dataset.column_names,
        }

        # Convert to pandas for easier analysis
        df = dataset.to_pandas()

        # Question length statistics
        if "question" in df.columns:
            df["question_length"] = df["question"].str.len()
            stats["avg_question_length"] = df["question_length"].mean()
            stats["max_question_length"] = df["question_length"].max()

        # Document statistics
        if "documents" in df.columns:
            df["num_documents"] = df["documents"].apply(len)
            stats["avg_num_documents"] = df["num_documents"].mean()
            stats["max_num_documents"] = df["num_documents"].max()

        # Response length statistics
        if "response" in df.columns:
            df["response_length"] = df["response"].str.len()
            stats["avg_response_length"] = df["response_length"].mean()

        return stats

    def save_statistics(self, datasets: Dict, output_file: str = "data/raw/dataset_stats.json"):
        """Save dataset statistics to a JSON file.

        Args:
            datasets: Dictionary of datasets
            output_file: Path to output JSON file
        """
        all_stats = {}

        for subset_name, dataset in datasets.items():
            if isinstance(dataset, dict):
                # Multiple splits
                all_stats[subset_name] = {}
                for split_name, split_data in dataset.items():
                    all_stats[subset_name][split_name] = self.get_dataset_statistics(split_data)
            else:
                # Single split
                all_stats[subset_name] = self.get_dataset_statistics(dataset)

        # Save to JSON
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(all_stats, f, indent=2)

        print(f"\n✓ Statistics saved to {output_path}")
        return all_stats

    def display_sample(self, dataset, num_samples: int = 1):
        """Display sample examples from dataset.

        Args:
            dataset: HuggingFace dataset
            num_samples: Number of samples to display
        """
        print("\n" + "="*80)
        print("SAMPLE EXAMPLES")
        print("="*80)

        for i in range(min(num_samples, len(dataset))):
            example = dataset[i]
            print(f"\nExample {i+1}:")
            print(f"ID: {example.get('id', 'N/A')}")
            print(f"\nQuestion: {example.get('question', 'N/A')}")

            if 'documents' in example:
                print(f"\nNumber of Documents: {len(example['documents'])}")
                print(f"First Document Preview: {example['documents'][0][:200]}...")

            print(f"\nResponse: {example.get('response', 'N/A')}")
            print("-" * 80)


def main():
    """Main function to download and explore RAGBench."""

    # Initialize downloader
    downloader = RAGBenchDownloader()

    # Download priority subsets for Phase 1
    priority_subsets = ["hotpotqa", "pubmedqa", "finqa", "msmarco"]

    print("Downloading priority subsets for GCP File Search evaluation...")
    print("="*80)

    datasets = {}
    for subset in priority_subsets:
        try:
            # Download test split only for initial exploration
            dataset = downloader.download_subset(subset, split="test")
            datasets[subset] = dataset["test"] if isinstance(dataset, dict) else dataset

            # Display sample
            print(f"\n{subset.upper()} - Sample:")
            downloader.display_sample(datasets[subset], num_samples=1)

        except Exception as e:
            print(f"Error downloading {subset}: {e}")

    # Save statistics
    if datasets:
        stats = downloader.save_statistics(datasets)

        # Print summary
        print("\n" + "="*80)
        print("DATASET SUMMARY")
        print("="*80)
        for subset, stat in stats.items():
            print(f"\n{subset.upper()}:")
            print(f"  Examples: {stat.get('num_examples', 'N/A')}")
            print(f"  Avg Question Length: {stat.get('avg_question_length', 'N/A'):.1f} chars")
            print(f"  Avg Documents: {stat.get('avg_num_documents', 'N/A'):.1f}")

    print("\n✓ Dataset download and exploration complete!")


if __name__ == "__main__":
    main()
