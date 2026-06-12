import numpy as np
import os

def apply_merge_to_array(arr, pair, new_id):
    """
    Optimized merge using NumPy vectorization.
    Replaces occurrences of (a, b) with new_id.
    """
    a, b = pair

    if len(arr) < 2:
        return arr

    matches = (arr[:-1] == a) & (arr[1:] == b)

    if not np.any(matches):
        return arr

    indices = np.where(matches)[0]

    if len(indices) > 1:
        keep = np.ones(len(indices), dtype=bool)
        for i in range(len(indices) - 1):
            if indices[i+1] == indices[i] + 1:
                keep[i+1] = False
        indices = indices[keep]

    new_arr = np.empty(len(arr) - len(indices), dtype=np.uint32)
    res_arr = arr.copy()
    res_arr[indices] = new_id

    mask = np.ones(len(arr), dtype=bool)
    mask[indices + 1] = False

    return res_arr[mask]

def apply_merge_to_shard(args):
    shard_path, out_path, pair, new_id = args
    arr = np.load(shard_path)
    merged = apply_merge_to_array(arr, pair, new_id)
    np.save(out_path, merged)
    return out_path
