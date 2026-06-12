import os
import regex as re
import numpy as np
from tqdm import tqdm

PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

compiled = re.compile(PATTERN)

def stream_chunks(file_path, chunk_size):
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        leftover = ""

        while True:
            raw = f.read(chunk_size)

            if not raw:
                break

            chunk = leftover + raw

            last_space = chunk.rfind(" ")

            if last_space != -1:
                yield chunk[:last_space]
                leftover = chunk[last_space:]
            else:
                yield chunk

        if leftover:
            yield leftover


def pretokenize_corpus(
    corpus_path,
    output_dir,
    shard_size_mb=64
):
    os.makedirs(output_dir, exist_ok=True)

    shard_bytes = shard_size_mb * 1024 * 1024

    shard_idx = 0

    for text in tqdm(
        stream_chunks(corpus_path, shard_bytes),
        desc="Pretokenizing"
    ):

        tokens = []

        chunks = compiled.findall(text)

        for c in chunks:
            arr = np.frombuffer(
                c.encode("utf-8"),
                dtype=np.uint8
            ).astype(np.uint32)

            if len(arr) > 0:
                tokens.append(arr)

        if not tokens:
            continue

        merged = np.concatenate(tokens)

        out_path = os.path.join(
            output_dir,
            f"shard_{shard_idx:05d}.npy"
        )

        np.save(out_path, merged)

        shard_idx += 1

    print(f"Saved {shard_idx} shards.")