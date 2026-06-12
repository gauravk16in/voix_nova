import os
import sys

# Ensure the project root is in the python path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from configs.tokenizer import *
from vnova.utils.filesystem import ensure_dirs
from vnova.tokenizer.pretokenize import pretokenize_corpus
from vnova.tokenizer.bpe import BPETokenizer

def main():
    # =========================================================
    # CREATE REQUIRED DIRECTORIES
    # =========================================================
    ensure_dirs([
        WORK_DIR,
        PRETOKEN_DIR,
        MERGED_DIR
    ])

    # =========================================================
    # CHECK FOR EXISTING PRETOKENIZED SHARDS
    # =========================================================
    existing_shards = sorted([
        x for x in os.listdir(PRETOKEN_DIR)
        if x.endswith(".npy")
    ])

    if len(existing_shards) == 0:
        print("=" * 60)
        print("NO PRETOKENIZED SHARDS FOUND")
        print("STARTING PRETOKENIZATION")
        print("=" * 60)

        pretokenize_corpus(
            CORPUS_PATH,
            PRETOKEN_DIR,
            shard_size_mb=SHARD_SIZE_MB
        )

        print("\nPretokenization complete.\n")
    else:
        print("=" * 60)
        print(f"FOUND {len(existing_shards)} EXISTING SHARDS")
        print("SKIPPING PRETOKENIZATION")
        print("=" * 60)

    # =========================================================
    # START TOKENIZER TRAINING
    # =========================================================
    print("=" * 60)
    print("INITIALIZING TOKENIZER TRAINING")
    print("=" * 60)

    tokenizer = BPETokenizer(
        SPECIAL_TOKENS
    )

    tokenizer.train(
        shard_dir=PRETOKEN_DIR,
        merged_dir=MERGED_DIR,
        vocab_size=VOCAB_SIZE,
        workers=NUM_WORKERS,
        save_path=TOKENIZER_PATH,
        save_every=SAVE_EVERY
    )

    print("\n" + "=" * 60)
    print("TOKENIZER TRAINING FINISHED")
    print(f"TOKENIZER SAVED TO: {TOKENIZER_PATH}")
    print("=" * 60)

if __name__ == "__main__":
    main()
