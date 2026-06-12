import numpy as np
import os
from collections import Counter
from multiprocessing import Pool
from tqdm import tqdm

def count_pairs_in_shard(path):
    # Load into memory for speed, 100MB is small enough
    arr = np.load(path)

    if len(arr) < 2:
        return Counter()

    # Bit-pack two uint32s into one uint64 for faster counting
    combined = (arr[:-1].astype(np.uint64) << 32) | arr[1:].astype(np.uint64)

    uniq, counts = np.unique(combined, return_counts=True)

    c = Counter()
    for val, cnt in zip(uniq, counts):
        a = int(val >> 32)
        b = int(val & 0xFFFFFFFF)
        c[(a, b)] = int(cnt)

    return c

def merge_counters(counters):
    total = Counter()
    for c in counters:
        total.update(c)
    return total

def count_pairs_parallel(shard_paths, workers):
    actual_workers = min(workers, len(shard_paths))

    if actual_workers <= 1:
        counters = [count_pairs_in_shard(p) for p in tqdm(shard_paths, desc="Counting pairs")]
    else:
        with Pool(actual_workers) as pool:
            counters = list(
                tqdm(
                    pool.imap(count_pairs_in_shard, shard_paths),
                    total=len(shard_paths),
                    desc="Counting pairs",
                    leave=False
                )
            )

    return merge_counters(counters)
