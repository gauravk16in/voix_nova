import os
import numpy as np
from multiprocessing import Pool
from tqdm import tqdm
from vnova.tokenizer.counter import count_pairs_parallel
from vnova.tokenizer.merger import apply_merge_to_shard
from vnova.utils.filesystem import save_tokenizer

class BPETokenizer:
    def __init__(self, special_tokens=None):
        # 0-255 are the base byte tokens
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.special_tokens = special_tokens if special_tokens else []
        
        # Special tokens start after base bytes
        self.special_to_id = {tok: 256 + i for i, tok in enumerate(self.special_tokens)}
        for tok, idx in self.special_to_id.items():
            self.vocab[idx] = tok.encode("utf-8")
            
        self.merges = {}

    def train(self, shard_dir, merged_dir, vocab_size, workers, save_path, save_every=100):
        os.makedirs(merged_dir, exist_ok=True)
        
        # Get list of shards
        shard_paths = sorted([
            os.path.join(shard_dir, f) for f in os.listdir(shard_dir)
            if f.endswith(".npy")
        ])
        
        current_shards = shard_paths
        
        start_id = 256 + len(self.special_tokens)
        num_merges = vocab_size - start_id
        
        print(f"Starting training: {len(current_shards)} shards, target vocab size {vocab_size}")
        
        for i in range(num_merges):
            new_id = start_id + i
            
            # 1. Count pairs
            stats = count_pairs_parallel(current_shards, workers)
            
            if not stats:
                print("No more pairs to merge.")
                break
                
            # 2. Find best pair
            best_pair = max(stats, key=stats.get)
            best_freq = stats[best_pair]
            
            if best_freq < 2:
                print(f"Stopping: Best frequency {best_freq} < 2")
                break
                
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            
            print(f"Merge {i+1}/{num_merges}: {best_pair} -> {new_id} (freq: {best_freq})")
            
            # 3. Apply merge to all shards
            iter_merged_dir = os.path.join(merged_dir, f"iter_{i % 2}")
            os.makedirs(iter_merged_dir, exist_ok=True)
            
            merge_args = []
            new_shard_paths = []
            for sp in current_shards:
                fname = os.path.basename(sp)
                out_path = os.path.join(iter_merged_dir, fname)
                merge_args.append((sp, out_path, best_pair, new_id))
                new_shard_paths.append(out_path)
            
            with Pool(workers) as pool:
                list(tqdm(pool.imap(apply_merge_to_shard, merge_args), 
                          total=len(merge_args), desc=f"Applying merge {new_id}"))
            
            current_shards = new_shard_paths
            
            # Save checkpoint
            if (i + 1) % save_every == 0:
                save_tokenizer(save_path, self.merges, self.special_tokens)
                
        # Final save
        save_tokenizer(save_path, self.merges, self.special_tokens)
        print(f"Tokenizer training complete. Saved to {save_path}")

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            pairs = [(ids[i], ids[i+1]) for i in range(len(ids)-1)]
            best_pair = None
            min_rank = float('inf')
            for p in pairs:
                rank = self.merges.get(p, float('inf'))
                if rank < min_rank:
                    min_rank = rank
                    best_pair = p
            
            if best_pair is None:
                break
                
            new_id = self.merges[best_pair]
            ids = self._merge_ids(ids, best_pair, new_id)
        return ids

    def _merge_ids(self, ids, pair, new_id):
        new_ids = []
        i = 0
        while i < len(ids):
            if i < len(ids)-1 and (ids[i], ids[i+1]) == pair:
                new_ids.append(new_id)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1
        return new_ids

    def decode(self, ids):
        parts = []
        for idx in ids:
            if idx in self.vocab:
                parts.append(self.vocab[idx])
        return b"".join(parts).decode("utf-8", errors="replace")
