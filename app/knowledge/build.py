"""Validate the reference data and build the retrieval index once: `python -m app.knowledge.build`.

The index is built in memory at first use (well under a second); this command is the check for an edit of the data
and shows which vector backend is active (character n-grams, or multilingual-e5-small when enabled and installed)."""

from __future__ import annotations

import sys
import time

from app.knowledge import validate
from app.knowledge.retriever import Retriever


def main() -> int:
    if validate.main():
        return 1
    started = time.perf_counter()
    retriever = Retriever()
    print(f"index: {len(retriever.docs)} documents, vectors: {retriever.backend}, "
          f"{(time.perf_counter() - started) * 1000:.0f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
