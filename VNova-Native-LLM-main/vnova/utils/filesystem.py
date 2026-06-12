import os
import json
import numpy as np

def ensure_dirs(paths):
    for p in paths:
        os.makedirs(p, exist_ok=True)

def save_tokenizer(path, merges, special_tokens):
    serializable = {
        f"{a},{b}": v
        for (a, b), v in merges.items()
    }

    with open(path, "w") as f:
        json.dump({
            "merges": serializable,
            "special_tokens": special_tokens
        }, f)

def load_numpy(path):
    return np.load(path, mmap_mode="r+")

def save_numpy(path, arr):
    np.save(path, arr)
