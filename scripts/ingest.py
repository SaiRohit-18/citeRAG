"""Index a folder of documents.

python -m scripts.ingest data/sample --reset
"""

import argparse
import time

from citerag.config import get_settings
from citerag.pipeline import RAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into CiteRAG")
    parser.add_argument("directory", help="Folder of .pdf / .md / .txt files")
    parser.add_argument("--reset", action="store_true", help="Clear the index first")
    args = parser.parse_args()

    start = time.perf_counter()
    pipeline = RAGPipeline.from_settings(get_settings(), with_llm=False)
    n_files, n_chunks = pipeline.ingest(args.directory, reset=args.reset)
    print(
        f"Indexed {n_files} files -> {n_chunks} chunks "
        f"({pipeline.retriever.store.count()} total) in {time.perf_counter() - start:.1f}s"
    )


if __name__ == "__main__":
    main()
