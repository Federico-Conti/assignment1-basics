from collections import Counter
from multiprocessing import Pool
import os
from pathlib import Path
import resource
import sys
import time
from typing import BinaryIO
import regex as re


PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def get_memory_usage_mb(who: int = resource.RUSAGE_SELF) -> float:
    """
    Restituisce il picco di memoria residente in MB.
    Su macOS ru_maxrss è in byte; su Linux è in KB.
    """

    usage = resource.getrusage(who)

    if sys.platform == "darwin":
        return usage.ru_maxrss / (1024 * 1024)

    return usage.ru_maxrss / 1024


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Divide un file in chunk cercando i confini sullo special token.
    In questo modo la pre-tokenizzazione può essere parallelizzata senza
    spezzare documenti TinyStories a metà.
    """

    assert isinstance(split_special_token, bytes)

    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)

        while True:
            mini_chunk = file.read(mini_chunk_size)

            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break

            initial_position += mini_chunk_size

    return sorted(set(chunk_boundaries))


def pretokenize_text(
    text: str,
    special_tokens: list[str],
) -> dict[tuple[bytes, ...], int]:
    """
    Special tokens: confini rigidi per il training BPE.
    Non devono comparire nei conteggi.
    """

    pretoken_counts: Counter[tuple[bytes, ...]] = Counter()

    if special_tokens:
        # Più sicuro ordinare per lunghezza decrescente se ci sono token sovrapposti.
        escaped_tokens = [
            re.escape(token)
            for token in sorted(special_tokens, key=len, reverse=True)
        ]
        special_pattern = "|".join(escaped_tokens)
        segments = re.split(special_pattern, text)
    else:
        segments = [text]

    for segment in segments:
        for match in re.finditer(PAT, segment):
            pretoken_str = match.group()
            pretoken_bytes = pretoken_str.encode("utf-8")
            pretoken_tuple = tuple(bytes([byte]) for byte in pretoken_bytes)
            pretoken_counts[pretoken_tuple] += 1

    return dict(pretoken_counts)


def pretokenize_file_chunk(
    args: tuple[str | Path, int, int, list[str]],
) -> dict[tuple[bytes, ...], int]:
    """
    Worker per pre-tokenizzare una porzione del file.
    """

    input_path, start, end, special_tokens = args

    with Path(input_path).open("rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8", errors="ignore")

    return pretokenize_text(text, special_tokens)


def pretokenize_file(
    input_path: str | Path,
    special_tokens: list[str],
    num_processes: int = 1,
) -> dict[tuple[bytes, ...], int]:
    """
    Pre-tokenizza il corpus.

    Con num_processes > 1 parallelizza solo questa fase, perché i conteggi
    dei pre-token nei chunk indipendenti si possono sommare.
    """

    if num_processes <= 1:
        text = Path(input_path).read_text(encoding="utf-8")
        return pretokenize_text(text, special_tokens)

    split_special_token = (
        special_tokens[0].encode("utf-8")
        if special_tokens
        else b"<|endoftext|>"
    )

    with Path(input_path).open("rb") as f:
        boundaries = find_chunk_boundaries(
            f,
            num_processes,
            split_special_token,
        )

    chunk_args = [
        (input_path, start, end, special_tokens)
        for start, end in zip(boundaries[:-1], boundaries[1:])
    ]

    pretoken_counts: Counter[tuple[bytes, ...]] = Counter()

    with Pool(processes=num_processes) as pool:
        for chunk_counts in pool.map(pretokenize_file_chunk, chunk_args):
            pretoken_counts.update(chunk_counts)

    return dict(pretoken_counts)


def count_pairs(
    pretoken_counts: dict[tuple[bytes, ...], int],
) -> dict[tuple[bytes, bytes], int]:
    """
    Conta globalmente le coppie adiacenti, ma solo dentro ciascun pre-token.
    """

    pair_counts: Counter[tuple[bytes, bytes]] = Counter()

    for pretoken, count in pretoken_counts.items():
        for i in range(len(pretoken) - 1):
            pair = (pretoken[i], pretoken[i + 1])
            pair_counts[pair] += count

    return dict(pair_counts)


def merge_pretoken(
    pretoken: tuple[bytes, ...],
    pair: tuple[bytes, bytes],
) -> tuple[bytes, ...]:
    """
    Applica un merge a un singolo pre-token.

    Esempio:
        pretoken = (b"l", b"o", b"w")
        pair = (b"l", b"o")

        output = (b"lo", b"w")
    """

    merged_token = pair[0] + pair[1]
    result: list[bytes] = []

    i = 0
    while i < len(pretoken):
        if (
            i < len(pretoken) - 1
            and pretoken[i] == pair[0]
            and pretoken[i + 1] == pair[1]
        ):
            result.append(merged_token)
            i += 2
        else:
            result.append(pretoken[i])
            i += 1

    return tuple(result)


def apply_merge_to_pretoken_counts(
    pretoken_counts: dict[tuple[bytes, ...], int],
    pair: tuple[bytes, bytes],
) -> dict[tuple[bytes, ...], int]:
    """
    Applica lo stesso merge a tutti i pre-token del corpus.
    """

    new_counts: Counter[tuple[bytes, ...]] = Counter()
    #+= count è una protezione corretta per i casi di collisione tra risultati
    for pretoken, count in pretoken_counts.items():
        merged_pretoken = merge_pretoken(pretoken, pair)
        new_counts[merged_pretoken] += count

    return dict(new_counts)


def initialize_vocab(special_tokens: list[str]) -> dict[int, bytes]:
    """
    Inizializza il vocabolario con:
        1. tutti i 256 byte
        2. gli special token
    """

    vocab: dict[int, bytes] = {}

    for i in range(256):
        vocab[i] = bytes([i])

    existing_tokens = set(vocab.values())

    for token in special_tokens:
        token_bytes = token.encode("utf-8")

        if token_bytes in existing_tokens:
            continue

        vocab[len(vocab)] = token_bytes
        existing_tokens.add(token_bytes)

    return vocab


def train_bpe(
    input_path: str | Path,
    vocab_size: int,
    special_tokens: list[str],
    num_processes: int = 1,
    return_metrics: bool = False,
) -> (
    tuple[dict[int, bytes], list[tuple[bytes, bytes]]]
    | tuple[dict[int, bytes], list[tuple[bytes, bytes]], dict[str, object]]
):
    """
    Training BPE naive.

    Restituisce:
        vocab:
            dict[int, bytes]
        merges:
            list[tuple[bytes, bytes]]
        metrics:
            dict opzionale con tempi, memoria, token più lungo e fase più lenta
    """

    total_start = time.perf_counter()
    memory_start_mb = get_memory_usage_mb()

    vocab = initialize_vocab(special_tokens)
    merges: list[tuple[bytes, bytes]] = []

    if vocab_size < len(vocab):
        raise ValueError(
            f"vocab_size={vocab_size} è più piccolo del vocabolario iniziale "
            f"di size {len(vocab)}"
        )

    pretokenize_start = time.perf_counter()
    pretoken_counts = pretokenize_file(
        input_path,
        special_tokens,
        num_processes,
    )
    pretokenize_time = time.perf_counter() - pretokenize_start
    num_initial_pretokens = len(pretoken_counts)
    # print_counts("INITIAL PRE-TOKEN COUNTS", pretoken_counts)

    count_pairs_time = 0.0
    apply_merge_time = 0.0
    iterations = 0

    while len(vocab) < vocab_size:
        count_pairs_start = time.perf_counter()
        pair_counts = count_pairs(pretoken_counts)
        count_pairs_time += time.perf_counter() - count_pairs_start
        
        if not pair_counts:
            break

        # print_counts("PAIR COUNTS", pair_counts)

        # Prima massimizza il count, poi in caso di pareggio
        # sceglie la coppia lessicograficamente maggiore.
        best_pair = max(
            pair_counts.items(),
            key=lambda item: (item[1], item[0]),
        )[0]

        # print(f"\nBest pair: {best_pair} -> {best_pair[0] + best_pair[1]}")

        new_token = best_pair[0] + best_pair[1]

        vocab[len(vocab)] = new_token 
        merges.append(best_pair)

        apply_merge_start = time.perf_counter()
        pretoken_counts = apply_merge_to_pretoken_counts(
            pretoken_counts,
            best_pair,
        )
        apply_merge_time += time.perf_counter() - apply_merge_start
        iterations += 1
        # print_counts("UPDATED PRE-TOKEN COUNTS AFTER ONE MERGE", pretoken_counts)

    if not return_metrics:
        return vocab, merges

    phase_times = {
        "pretokenization": pretokenize_time,
        "count_pairs": count_pairs_time,
        "apply_merges": apply_merge_time,
    }
    slowest_phase = max(phase_times.items(), key=lambda item: item[1])[0]
    longest_token = max(vocab.values(), key=len)

    metrics: dict[str, object] = {
        "total_time_seconds": time.perf_counter() - total_start,
        "memory_start_mb": memory_start_mb,
        "memory_peak_mb": get_memory_usage_mb(),
        "children_memory_peak_mb": get_memory_usage_mb(resource.RUSAGE_CHILDREN),
        "num_processes": num_processes,
        "num_iterations": iterations,
        "num_initial_pretokens": num_initial_pretokens,
        "phase_times_seconds": phase_times,
        "slowest_phase": slowest_phase,
        "longest_token_bytes": longest_token,
        "longest_token_length_bytes": len(longest_token),
        "longest_token_text": longest_token.decode("utf-8", errors="replace"),
    }

    return vocab, merges, metrics


def print_counts(
    title: str,
    counts: dict,
) -> None:
    print(f"\n{title}:")
    print("{")
    for key, value in counts.items():
        print(f"    {key}: {value},")
    print("}")
