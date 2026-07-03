"""
1. Carica il tokenizer TinyStories già addestrato da:
   my-test/out/vocab.json
   my-test/out/merges.txt

2. Apre:
   data/TinyStoriesV2-GPT4-valid.txt

3. Sceglie 10 documenti TinyStories a caso.

4. Tokenizza quei 10 documenti.

5. Calcola:
   bytes/token = byte del testo originale / numero di token prodotti

6. Misura anche quanto tempo ci mette a tokenizzare.

7. Usa quella velocità per stimare quanto tempo servirebbe per tokenizzare 825GB.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cs336_basics.tokenizer import Tokenizer


END_OF_TEXT = "<|endoftext|>"
PILE_SIZE_BYTES = 825 * 1000**3


def load_documents(path: Path, limit: int | None = None) -> list[str]:
    text = path.read_text(encoding="utf-8")
    documents = [doc for doc in text.split(END_OF_TEXT) if doc.strip()]

    if limit is not None:
        documents = documents[:limit]

    return documents


def sample_documents(
    documents: list[str],
    sample_size: int,
    seed: int,
) -> list[str]:
    if len(documents) <= sample_size:
        return documents

    rng = random.Random(seed)
    return rng.sample(documents, sample_size)


def format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.2f} seconds"
    if seconds < 3600:
        return f"{seconds / 60:.2f} minutes"
    if seconds < 86400:
        return f"{seconds / 3600:.2f} hours"
    return f"{seconds / 86400:.2f} days"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="TinyStories tokenizer experiment: compression and throughput."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "TinyStoriesV2-GPT4-valid.txt",
        help="TinyStories file to sample from.",
    )
    parser.add_argument(
        "--vocab-path",
        type=Path,
        default=Path(__file__).resolve().parent / "out" / "vocab.json",
        help="Path to the trained TinyStories vocab.json.",
    )
    parser.add_argument(
        "--merges-path",
        type=Path,
        default=Path(__file__).resolve().parent / "out" / "merges.txt",
        help="Path to the trained TinyStories merges.txt.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=10,
        help="Number of TinyStories documents to sample.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed used to sample documents.",
    )
    parser.add_argument(
        "--max-documents",
        type=int,
        default=None,
        help="Optional cap for quick local experiments.",
    )
    args = parser.parse_args()

    tokenizer = Tokenizer.from_files(
        args.vocab_path,
        args.merges_path,
        special_tokens=[END_OF_TEXT],
    )

    documents = load_documents(args.data_path, limit=args.max_documents)
    sampled_documents = sample_documents(documents, args.sample_size, args.seed)
    sampled_text = END_OF_TEXT.join(sampled_documents)
    sampled_bytes = len(sampled_text.encode("utf-8"))

    start = time.perf_counter()
    token_ids = tokenizer.encode(sampled_text)
    elapsed_seconds = time.perf_counter() - start

    num_tokens = len(token_ids)
    compression_ratio = sampled_bytes / num_tokens
    throughput = sampled_bytes / elapsed_seconds
    pile_seconds = PILE_SIZE_BYTES / throughput

    print(f"Documents sampled: {len(sampled_documents)}")
    print(f"Input bytes: {sampled_bytes}")
    print(f"Output tokens: {num_tokens}")
    print(f"Compression ratio: {compression_ratio:.2f} bytes/token")
    print(f"Tokenizer throughput: {throughput:,.0f} bytes/second")
    print(f"Estimated time for 825GB Pile: {format_seconds(pile_seconds)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
