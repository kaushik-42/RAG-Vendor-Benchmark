"""
Weights & Biases logger for RAG Vendor Benchmark experiments.

This module provides a wrapper around wandb for experiment tracking,
metrics logging, and visualization.
"""

import os
from typing import Dict, Any, Optional, List
import json
from pathlib import Path


class WandbLogger:
    """Logger for tracking RAG experiments with Weights & Biases."""

    def __init__(
        self,
        project: str = "rag-vendor-benchmark",
        experiment_name: str = None,
        config: Dict[str, Any] = None,
        tags: List[str] = None,
        group: str = None,
        enabled: bool = None
    ):
        """Initialize wandb logger.

        Args:
            project: wandb project name
            experiment_name: Name for this experiment run
            config: Configuration dictionary (hyperparameters, settings)
            tags: List of tags for filtering runs
            group: Group name for related experiments
            enabled: Enable/disable wandb. If None, reads from env USE_WANDB
        """
        self.project = project
        self.experiment_name = experiment_name or "unnamed-experiment"
        self.config = config or {}
        self.tags = tags or []
        self.group = group

        # Check if wandb should be enabled
        if enabled is None:
            enabled = os.environ.get('USE_WANDB', 'false').lower() == 'true'

        self.enabled = enabled
        self.run = None

        if self.enabled:
            self._init_wandb()
        else:
            print("wandb logging is disabled. Set USE_WANDB=true to enable.")

    def _init_wandb(self):
        """Initialize wandb run."""
        try:
            import wandb

            self.run = wandb.init(
                project=self.project,
                name=self.experiment_name,
                config=self.config,
                tags=self.tags,
                group=self.group,
                reinit=True
            )

            print(f"✓ wandb initialized: {self.run.url}")

        except ImportError:
            print("⚠ wandb not installed. Install with: pip install wandb")
            self.enabled = False
        except Exception as e:
            print(f"⚠ Failed to initialize wandb: {e}")
            print("  Continuing without wandb logging...")
            self.enabled = False

    def log_metrics(self, metrics: Dict[str, float], step: int = None):
        """Log metrics to wandb.

        Args:
            metrics: Dictionary of metric names and values
            step: Optional step number (e.g., batch number)
        """
        if not self.enabled:
            print(f"Metrics (step {step}): {metrics}")
            return

        try:
            import wandb
            if step is not None:
                wandb.log(metrics, step=step)
            else:
                wandb.log(metrics)
        except Exception as e:
            print(f"⚠ Failed to log metrics: {e}")

    def log_example(
        self,
        question: str,
        predicted_answer: str,
        ground_truth: str = None,
        retrieved_docs: List[str] = None,
        metadata: Dict[str, Any] = None
    ):
        """Log an example prediction.

        Args:
            question: The query/question
            predicted_answer: Model's predicted answer
            ground_truth: Ground truth answer (if available)
            retrieved_docs: List of retrieved document snippets
            metadata: Additional metadata (scores, citations, etc.)
        """
        if not self.enabled:
            return

        try:
            import wandb

            example_data = {
                "question": question,
                "predicted": predicted_answer,
            }

            if ground_truth:
                example_data["ground_truth"] = ground_truth

            if retrieved_docs:
                example_data["retrieved_docs"] = retrieved_docs

            if metadata:
                example_data.update(metadata)

            # Create a table for examples
            if not hasattr(self, 'examples_table'):
                columns = list(example_data.keys())
                self.examples_table = wandb.Table(columns=columns)

            self.examples_table.add_data(*example_data.values())

        except Exception as e:
            print(f"⚠ Failed to log example: {e}")

    def log_dataset_split_metrics(
        self,
        split_name: str,
        metrics: Dict[str, float]
    ):
        """Log metrics for a specific dataset split.

        Args:
            split_name: Name of the split (e.g., 'test', 'validation')
            metrics: Dictionary of metrics
        """
        prefixed_metrics = {
            f"{split_name}/{k}": v for k, v in metrics.items()
        }
        self.log_metrics(prefixed_metrics)

    def log_summary(self, summary: Dict[str, Any]):
        """Log summary statistics at end of experiment.

        Args:
            summary: Dictionary of summary statistics
        """
        if not self.enabled:
            print(f"Summary: {json.dumps(summary, indent=2)}")
            return

        try:
            import wandb
            for key, value in summary.items():
                wandb.run.summary[key] = value
        except Exception as e:
            print(f"⚠ Failed to log summary: {e}")

    def log_table(
        self,
        name: str,
        data: List[List[Any]],
        columns: List[str]
    ):
        """Log a table to wandb.

        Args:
            name: Name of the table
            data: List of rows (each row is a list of values)
            columns: List of column names
        """
        if not self.enabled:
            return

        try:
            import wandb
            table = wandb.Table(columns=columns, data=data)
            wandb.log({name: table})
        except Exception as e:
            print(f"⚠ Failed to log table: {e}")

    def log_comparison_chart(
        self,
        title: str,
        x_values: List[Any],
        y_values: List[float],
        x_label: str = "x",
        y_label: str = "y"
    ):
        """Log a simple comparison chart.

        Args:
            title: Chart title
            x_values: X-axis values (e.g., model names)
            y_values: Y-axis values (e.g., scores)
            x_label: X-axis label
            y_label: Y-axis label
        """
        if not self.enabled:
            return

        try:
            import wandb
            data = [[x, y] for x, y in zip(x_values, y_values)]
            table = wandb.Table(data=data, columns=[x_label, y_label])

            wandb.log({
                title: wandb.plot.bar(
                    table, x_label, y_label, title=title
                )
            })
        except Exception as e:
            print(f"⚠ Failed to log chart: {e}")

    def save_artifact(
        self,
        artifact_name: str,
        artifact_type: str,
        file_or_dir: str,
        description: str = None
    ):
        """Save a file or directory as a wandb artifact.

        Args:
            artifact_name: Name of the artifact
            artifact_type: Type (e.g., 'dataset', 'model', 'results')
            file_or_dir: Path to file or directory
            description: Optional description
        """
        if not self.enabled:
            print(f"Artifact (not saved): {artifact_name} -> {file_or_dir}")
            return

        try:
            import wandb

            artifact = wandb.Artifact(
                name=artifact_name,
                type=artifact_type,
                description=description
            )

            path = Path(file_or_dir)
            if path.is_file():
                artifact.add_file(file_or_dir)
            elif path.is_dir():
                artifact.add_dir(file_or_dir)

            wandb.log_artifact(artifact)
            print(f"✓ Saved artifact: {artifact_name}")

        except Exception as e:
            print(f"⚠ Failed to save artifact: {e}")

    def finish(self):
        """Finish the wandb run."""
        if self.enabled and self.run:
            try:
                # Log examples table if it exists
                if hasattr(self, 'examples_table'):
                    import wandb
                    wandb.log({"examples": self.examples_table})

                self.run.finish()
                print("✓ wandb run finished")
            except Exception as e:
                print(f"⚠ Failed to finish wandb run: {e}")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.finish()


def create_logger(
    experiment_name: str,
    config: Dict[str, Any] = None,
    **kwargs
) -> WandbLogger:
    """Factory function to create a wandb logger.

    Args:
        experiment_name: Name for this experiment
        config: Configuration dictionary
        **kwargs: Additional arguments for WandbLogger

    Returns:
        WandbLogger instance
    """
    return WandbLogger(
        experiment_name=experiment_name,
        config=config,
        **kwargs
    )
