import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cs336_basics.bpe import train_bpe


def bytes_to_unicode() -> dict[int, str]:
    """
    trasformo bytes in caratteri Unicode visibili, uno per uno
    Se token_bytes è:
    b" disappointment"
    allora Python lo vede come una sequenza di byte:
    32  -> spazio
    100 -> d
    105 -> i
    115 -> s
    97  -> a
    112 -> p
    ...
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        """ 
        per tutti gli altri byte, usa un carattere Unicode artificiale a partire da 256, cioè U+0100, U+0101, U+0102, ecc.
        Quindi vengono convertiti soprattutto i byte non comodi da vedere/salvare, tipo:
        """
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(n) for n in cs]))


def token_bytes_to_gpt2_string(token_bytes: bytes) -> str:
    byte_encoder = bytes_to_unicode()
    return "".join(byte_encoder[b] for b in token_bytes)


def save_vocab(vocab: dict[int, bytes], path: Path) -> None:
    gpt2_vocab = {
        token_bytes_to_gpt2_string(token_bytes): token_id
        for token_id, token_bytes in sorted(vocab.items())
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(gpt2_vocab, f)


def save_merges(merges: list[tuple[bytes, bytes]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for left, right in merges:
            left_token = token_bytes_to_gpt2_string(left)
            right_token = token_bytes_to_gpt2_string(right)
            f.write(f"{left_token} {right_token}\n")


def main() -> int:
    here = Path(__file__).resolve().parent
    input_path = here / "../data/TinyStoriesV2-GPT4-train.txt"
    output_dir = here / "out"
    output_dir.mkdir(exist_ok=True)

    vocab_path = output_dir / "vocab.json"
    merges_path = output_dir / "merges.txt"

    special_tokens = ["<|endoftext|>"]
    vocab_size = 10000
    num_processes =  os.cpu_count() or 1

    print(f"Num of processes: {num_processes}")
    
    vocab, merges, metrics = train_bpe(
        input_path=input_path,
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        num_processes=num_processes,
        return_metrics=True,
    )

    save_vocab(vocab, vocab_path)
    save_merges(merges, merges_path)

    print(f"Saved vocab to {vocab_path}")
    print(f"Saved merges to {merges_path}")
    print(f"Final vocab size: {len(vocab)}")
    print(f"Number of merges: {len(merges)}")
    print(f"Training time: {metrics['total_time_seconds']:.2f} seconds")
    print(f"Peak memory: {metrics['memory_peak_mb']:.2f} MB")
    print(
        "Longest token: "
        f"{metrics['longest_token_text']!r} "
        f"({metrics['longest_token_length_bytes']} bytes)"
    )
    print(f"Slowest phase: {metrics['slowest_phase']}")
    print("Phase times:")
    for phase, seconds in metrics["phase_times_seconds"].items():
        print(f"  {phase}: {seconds:.2f} seconds")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
