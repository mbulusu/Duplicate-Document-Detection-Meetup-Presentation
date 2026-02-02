#!/usr/bin/env python3
"""
Quick Start Example

A simple example showing how to use the DuplicateDetectionPipeline.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pipeline import DuplicateDetectionPipeline


def main():
    """Run a quick duplicate detection example."""
    # Create pipeline with 87% similarity threshold
    pipeline = DuplicateDetectionPipeline(similarity_threshold=0.87)

    # Run the complete pipeline
    results = pipeline.run_pipeline(corpus_size=11000)

    # Access results
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    print(f"Similarity scores computed: {len(results['similarity_scores'])}")
    print(f"Candidate duplicates found: {len(results['candidate_duplicates'])}")
    print(f"Predicted duplicates: {len(results['predicted_duplicates'])}")


if __name__ == "__main__":
    main()
