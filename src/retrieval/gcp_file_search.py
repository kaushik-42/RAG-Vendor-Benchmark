"""
GCP File Search Tool integration for RAG evaluation.

This module provides a wrapper around GCP's Gemini File Search Tool
for document upload, indexing, and retrieval.
"""

import os
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
import json


class GCPFileSearchClient:
    """Client for GCP Gemini File Search Tool."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-2.0-flash-exp"
    ):
        """Initialize GCP File Search client.

        Args:
            api_key: Google API key (reads from GOOGLE_API_KEY env if None)
            model_name: Gemini model to use
        """
        try:
            import google.generativeai as genai
            self.genai = genai
        except ImportError:
            raise ImportError(
                "google-generativeai not installed. "
                "Install with: pip install google-generativeai"
            )

        # Get API key
        self.api_key = api_key or os.environ.get('GOOGLE_API_KEY')
        if not self.api_key:
            raise ValueError(
                "API key not found. Set GOOGLE_API_KEY environment variable "
                "or pass api_key parameter."
            )

        # Configure API
        self.genai.configure(api_key=self.api_key)
        self.model_name = model_name

        # Store references
        self.file_search_store = None
        self.uploaded_files = {}
        self.model = None

    def create_file_search_store(
        self,
        store_name: str,
        display_name: str = None
    ) -> Any:
        """Create a new File Search store.

        Args:
            store_name: Unique name for the store
            display_name: Human-readable display name

        Returns:
            File Search store object
        """
        print(f"Creating File Search store: {store_name}...")

        try:
            # Create store
            self.file_search_store = self.genai.create_file_search_store(
                display_name=display_name or store_name
            )

            print(f"✓ File Search store created: {self.file_search_store.name}")
            return self.file_search_store

        except Exception as e:
            print(f"✗ Failed to create File Search store: {e}")
            raise

    def list_file_search_stores(self) -> List[Any]:
        """List all File Search stores.

        Returns:
            List of File Search store objects
        """
        try:
            stores = list(self.genai.list_file_search_stores())
            print(f"Found {len(stores)} File Search stores")
            return stores
        except Exception as e:
            print(f"✗ Failed to list stores: {e}")
            return []

    def upload_file(
        self,
        file_path: str,
        display_name: str = None,
        mime_type: str = None
    ) -> Any:
        """Upload a single file to Gemini.

        Args:
            file_path: Path to file
            display_name: Display name for file
            mime_type: MIME type (auto-detected if None)

        Returns:
            Uploaded file object
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        # Auto-detect MIME type if not provided
        if mime_type is None:
            suffix = file_path.suffix.lower()
            mime_types = {
                '.txt': 'text/plain',
                '.json': 'application/json',
                '.jsonl': 'application/jsonl',
                '.pdf': 'application/pdf',
                '.csv': 'text/csv',
            }
            mime_type = mime_types.get(suffix, 'text/plain')

        try:
            uploaded_file = self.genai.upload_file(
                path=str(file_path),
                display_name=display_name or file_path.name,
                mime_type=mime_type
            )

            # Wait for file to be processed
            while uploaded_file.state.name == "PROCESSING":
                time.sleep(1)
                uploaded_file = self.genai.get_file(uploaded_file.name)

            if uploaded_file.state.name == "FAILED":
                raise Exception(f"File processing failed: {uploaded_file.state}")

            self.uploaded_files[file_path.name] = uploaded_file
            return uploaded_file

        except Exception as e:
            print(f"✗ Failed to upload {file_path}: {e}")
            raise

    def upload_directory(
        self,
        directory_path: str,
        pattern: str = "*.txt",
        max_files: Optional[int] = None
    ) -> List[Any]:
        """Upload all files from a directory.

        Args:
            directory_path: Path to directory
            pattern: File pattern (e.g., '*.txt', '*.json')
            max_files: Maximum number of files to upload

        Returns:
            List of uploaded file objects
        """
        directory = Path(directory_path)

        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        # Find files
        files = list(directory.glob(pattern))

        if max_files:
            files = files[:max_files]

        print(f"Uploading {len(files)} files from {directory}...")

        uploaded = []
        for idx, file_path in enumerate(files):
            try:
                uploaded_file = self.upload_file(file_path)
                uploaded.append(uploaded_file)

                if (idx + 1) % 10 == 0:
                    print(f"  Uploaded {idx + 1}/{len(files)} files")

            except Exception as e:
                print(f"  ⚠ Skipped {file_path}: {e}")

        print(f"✓ Uploaded {len(uploaded)}/{len(files)} files")
        return uploaded

    def add_files_to_store(
        self,
        file_objects: List[Any],
        store_name: str = None
    ):
        """Add uploaded files to File Search store.

        Args:
            file_objects: List of uploaded file objects
            store_name: Store to add to (uses current store if None)
        """
        if store_name:
            # Find store by name
            stores = self.list_file_search_stores()
            self.file_search_store = next(
                (s for s in stores if s.display_name == store_name),
                None
            )
            if not self.file_search_store:
                raise ValueError(f"Store not found: {store_name}")

        if not self.file_search_store:
            raise ValueError("No File Search store set. Call create_file_search_store() first.")

        print(f"Adding {len(file_objects)} files to store...")

        try:
            # Add files to store
            for file_obj in file_objects:
                self.file_search_store.add_file(file_obj)

            print(f"✓ Added {len(file_objects)} files to store")

        except Exception as e:
            print(f"✗ Failed to add files to store: {e}")
            raise

    def query(
        self,
        question: str,
        max_results: int = 5,
        return_citations: bool = True
    ) -> Dict[str, Any]:
        """Query the File Search store with a question.

        Args:
            question: Question to ask
            max_results: Maximum number of results to retrieve
            return_citations: Whether to include citations

        Returns:
            Dictionary with answer, citations, and metadata
        """
        if not self.file_search_store:
            raise ValueError("No File Search store set.")

        # Initialize model if not already done
        if not self.model:
            self.model = self.genai.GenerativeModel(
                model_name=self.model_name,
                tools=[self.file_search_store]
            )

        try:
            start_time = time.time()

            # Generate response
            response = self.model.generate_content(question)

            latency = (time.time() - start_time) * 1000  # Convert to ms

            # Extract answer
            answer = response.text if response.text else ""

            # Extract citations/grounding
            citations = []
            if return_citations and hasattr(response, 'candidates'):
                for candidate in response.candidates:
                    if hasattr(candidate, 'grounding_metadata'):
                        grounding = candidate.grounding_metadata
                        if grounding and hasattr(grounding, 'grounding_chunks'):
                            for chunk in grounding.grounding_chunks:
                                citations.append({
                                    "content": chunk.content if hasattr(chunk, 'content') else "",
                                    "source": chunk.source if hasattr(chunk, 'source') else ""
                                })

            return {
                "question": question,
                "answer": answer,
                "citations": citations,
                "latency_ms": latency,
                "model": self.model_name,
                "num_citations": len(citations)
            }

        except Exception as e:
            print(f"✗ Query failed: {e}")
            raise

    def batch_query(
        self,
        questions: List[str],
        max_results: int = 5,
        delay_ms: int = 0
    ) -> List[Dict[str, Any]]:
        """Query multiple questions.

        Args:
            questions: List of questions
            max_results: Maximum results per query
            delay_ms: Delay between queries (for rate limiting)

        Returns:
            List of result dictionaries
        """
        results = []

        print(f"Querying {len(questions)} questions...")

        for idx, question in enumerate(questions):
            try:
                result = self.query(question, max_results=max_results)
                results.append(result)

                if (idx + 1) % 10 == 0:
                    print(f"  Processed {idx + 1}/{len(questions)} queries")

                # Rate limiting
                if delay_ms > 0:
                    time.sleep(delay_ms / 1000)

            except Exception as e:
                print(f"  ⚠ Failed query {idx}: {e}")
                results.append({
                    "question": question,
                    "answer": "",
                    "error": str(e)
                })

        print(f"✓ Completed {len(results)} queries")
        return results

    def delete_store(self, store_name: str = None):
        """Delete a File Search store.

        Args:
            store_name: Name of store to delete (uses current if None)
        """
        if store_name:
            stores = self.list_file_search_stores()
            store = next(
                (s for s in stores if s.display_name == store_name),
                None
            )
        else:
            store = self.file_search_store

        if not store:
            print("⚠ No store to delete")
            return

        try:
            store.delete()
            print(f"✓ Deleted store: {store.display_name}")

            if store == self.file_search_store:
                self.file_search_store = None

        except Exception as e:
            print(f"✗ Failed to delete store: {e}")

    def get_store_info(self) -> Dict[str, Any]:
        """Get information about current File Search store.

        Returns:
            Dictionary with store information
        """
        if not self.file_search_store:
            return {"error": "No store set"}

        try:
            return {
                "name": self.file_search_store.name,
                "display_name": self.file_search_store.display_name,
                "create_time": str(self.file_search_store.create_time),
                "update_time": str(self.file_search_store.update_time),
            }
        except Exception as e:
            return {"error": str(e)}


def main():
    """Test GCP File Search integration."""
    import argparse

    parser = argparse.ArgumentParser(description="Test GCP File Search")
    parser.add_argument("--test", action="store_true", help="Run basic test")
    parser.add_argument("--list-stores", action="store_true", help="List all stores")

    args = parser.parse_args()

    # Create client
    client = GCPFileSearchClient()

    if args.list_stores:
        stores = client.list_file_search_stores()
        for store in stores:
            print(f"  - {store.display_name} ({store.name})")

    elif args.test:
        print("Running basic test...")
        print("✓ Client initialized successfully")
        print(f"✓ Model: {client.model_name}")
        print("\nTo use File Search:")
        print("  1. Upload files: client.upload_file('path/to/file.txt')")
        print("  2. Create store: client.create_file_search_store('my-store')")
        print("  3. Add files: client.add_files_to_store([file1, file2])")
        print("  4. Query: client.query('What is X?')")


if __name__ == "__main__":
    main()
