"""
Test Weights & Biases setup and integration.

This script verifies that wandb is properly installed and configured.
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def check_wandb_installed():
    """Check if wandb is installed."""
    print("Checking wandb installation...")
    try:
        import wandb
        print(f"  ✓ wandb installed (version {wandb.__version__})")
        return True
    except ImportError:
        print("  ✗ wandb not installed")
        print("  Install with: pip install wandb")
        return False


def check_api_key():
    """Check if wandb API key is configured."""
    print("\nChecking wandb API key...")

    # Try to load from .env file
    env_file = project_root / '.env'
    if env_file.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(env_file)
            print("  ✓ .env file loaded")
        except ImportError:
            pass

    # Check if logged in
    try:
        import wandb
        api_key = wandb.api.api_key

        if api_key:
            print(f"  ✓ API key found (starts with: {api_key[:10]}...)")
            return True
        else:
            print("  ✗ API key not found")
            print("\n  Login with: wandb login")
            print("  Or set WANDB_API_KEY in .env file")
            return False

    except Exception as e:
        print(f"  ✗ Failed to check API key: {e}")
        print("\n  Login with: wandb login")
        return False


def test_basic_logging():
    """Test basic wandb logging functionality."""
    print("\nTesting basic logging...")

    try:
        import wandb

        # Initialize a test run
        run = wandb.init(
            project="rag-vendor-benchmark-test",
            name="setup-verification",
            config={
                "test": True,
                "purpose": "verify_setup"
            },
            tags=["test", "setup"],
            reinit=True
        )

        print(f"  ✓ Test run created")
        print(f"  ✓ Run URL: {run.url}")

        # Log some test metrics
        wandb.log({
            "test_metric": 0.95,
            "another_metric": 42
        })
        print("  ✓ Logged test metrics")

        # Create a test table
        table = wandb.Table(
            columns=["metric", "value"],
            data=[
                ["faithfulness", 0.92],
                ["relevance", 0.88],
                ["latency", 1.2]
            ]
        )
        wandb.log({"test_table": table})
        print("  ✓ Created test table")

        # Finish run
        run.finish()
        print("  ✓ Run finished successfully")

        return True

    except Exception as e:
        print(f"  ✗ Failed to test logging: {e}")
        return False


def test_logger_class():
    """Test the custom WandbLogger class."""
    print("\nTesting WandbLogger class...")

    try:
        from src.utils.wandb_logger import WandbLogger

        # Create logger with wandb disabled for testing
        logger = WandbLogger(
            experiment_name="test-logger-class",
            config={"test": True},
            tags=["test"],
            enabled=True  # Force enable for this test
        )

        # Test logging metrics
        logger.log_metrics({
            "accuracy": 0.95,
            "f1_score": 0.92
        })
        print("  ✓ Logged metrics successfully")

        # Test logging example
        logger.log_example(
            question="What is RAG?",
            predicted_answer="Retrieval Augmented Generation",
            ground_truth="RAG is a technique...",
            metadata={"score": 0.95}
        )
        print("  ✓ Logged example successfully")

        # Test summary
        logger.log_summary({
            "total_examples": 100,
            "avg_accuracy": 0.93
        })
        print("  ✓ Logged summary successfully")

        # Finish
        logger.finish()
        print("  ✓ Logger finished successfully")

        return True

    except Exception as e:
        print(f"  ✗ Failed to test logger class: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all wandb tests."""
    print("="*80)
    print("Weights & Biases Setup Verification")
    print("="*80)

    results = {}

    # Check installation
    results["Installation"] = check_wandb_installed()
    if not results["Installation"]:
        print("\n❌ Please install wandb first: pip install wandb")
        return 1

    # Check API key
    results["API Key"] = check_api_key()
    if not results["API Key"]:
        print("\n❌ Please login to wandb: wandb login")
        print("   Get your API key from: https://wandb.ai/authorize")
        return 1

    # Test basic logging
    results["Basic Logging"] = test_basic_logging()

    # Test logger class
    results["Logger Class"] = test_logger_class()

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)

    all_passed = all(results.values())

    for name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {name}")

    if all_passed:
        print("\n✓ All tests passed! wandb is ready to use.")
        print("\nTo use wandb in experiments:")
        print("  1. Set USE_WANDB=true in .env file")
        print("  2. Run experiments normally")
        print("  3. View results at: https://wandb.ai")
        return 0
    else:
        print("\n❌ Some tests failed. Please fix the issues above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
