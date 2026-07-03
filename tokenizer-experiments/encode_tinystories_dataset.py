from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from collections.abc import Iterator

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cs336_basics.tokenizer import Tokenizer


END_OF_TEXT = "<|endoftext|>"


def iter_text_pieces(path: Path, chunk_size: int) -> Iterator[str]:
    """
    Yield text split on TinyStories document boundaries.

    This keeps the special token as its own piece, so encoding this iterator is
    equivalent to encoding the full file but avoids loading the full corpus.
    """

    buffer = ""
    first_piece = True

    with path.open("r", encoding="utf-8") as f:
        while True:
            chunk = f.read(chunk_size)
            if chunk == "":
                break

            buffer += chunk
            parts = buffer.split(END_OF_TEXT)
            buffer = parts.pop()

            for part in parts:
                if not first_piece:
                    yield END_OF_TEXT
                if part:
                    yield part
                first_piece = False

    if not first_piece:
        yield END_OF_TEXT
    if buffer:
        yield buffer


def count_tokens(
    tokenizer: Tokenizer,
    input_path: Path,
    chunk_size: int,
) -> tuple[int, int]:
    num_tokens = 0
    max_token_id = 0

    for piece in iter_text_pieces(input_path, chunk_size):
        token_ids = tokenizer.encode(piece)
        num_tokens += len(token_ids)
        if token_ids:
            max_token_id = max(max_token_id, max(token_ids))

    return num_tokens, max_token_id


def write_tokens(
    tokenizer: Tokenizer,
    input_path: Path,
    output_path: Path,
    num_tokens: int,
    chunk_size: int,
) -> None:
    token_array = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.uint16,
        shape=(num_tokens,),
    )

    offset = 0
    for piece in iter_text_pieces(input_path, chunk_size):
        token_ids = tokenizer.encode(piece)
        next_offset = offset + len(token_ids)
        token_array[offset:next_offset] = np.asarray(token_ids, dtype=np.uint16)
        offset = next_offset

    token_array.flush()


def encode_file(
    tokenizer: Tokenizer,
    input_path: Path,
    output_path: Path,
    chunk_size: int,
) -> None:
    if output_path.exists():
        print(f"Skipping {output_path}, already exists.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    num_tokens, max_token_id = count_tokens(tokenizer, input_path, chunk_size)

    if num_tokens == 0:
        raise ValueError(f"{input_path} produced no tokens.")

    if max_token_id > np.iinfo(np.uint16).max:
        raise ValueError(
            f"{input_path} contains token id {max_token_id}, which does not fit in uint16."
        )

    write_tokens(tokenizer, input_path, output_path, num_tokens, chunk_size)
    elapsed_seconds = time.perf_counter() - start

    input_bytes = input_path.stat().st_size
    print(f"Encoded {input_path}")
    print(f"  output: {output_path}")
    print(f"  tokens: {num_tokens:,}")
    print(f"  bytes/token: {input_bytes / num_tokens:.2f}")
    print(f"  time: {elapsed_seconds:.2f} seconds")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Encode TinyStories train/valid datasets as uint16 token ID arrays."
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "TinyStoriesV2-GPT4-train.txt",
        help="TinyStories training text file.",
    )
    parser.add_argument(
        "--valid-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "TinyStoriesV2-GPT4-valid.txt",
        help="TinyStories validation/development text file.",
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
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "encoded",
        help="Directory where .npy token arrays will be written.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=16 * 1024 * 1024,
        help="Number of text characters to read at a time.",
    )
    args = parser.parse_args()

    tokenizer = Tokenizer.from_files(
        args.vocab_path,
        args.merges_path,
        special_tokens=[END_OF_TEXT],
    )

    encode_file(
        tokenizer,
        args.train_path,
        args.output_dir / "tinystories_train.npy",
        args.chunk_size,
    )
    encode_file(
        tokenizer,
        args.valid_path,
        args.output_dir / "tinystories_valid.npy",
        args.chunk_size,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
