import os

# ===== PATHS =====

# Fixed path to point correctly within the workspace
CORPUS_PATH = "/home/sicrnsit/projects/VN_LLM/datasets/cleaned/cleaned_corpus.txt"

WORK_DIR = "/home/sicrnsit/projects/VN_LLM/datasets/cleaned/tokenizer_workspace"

PRETOKEN_DIR = os.path.join(WORK_DIR, "pretokenized")
MERGED_DIR = os.path.join(WORK_DIR, "merged")

TOKENIZER_PATH = os.path.join(WORK_DIR, "tokenizer.json")

# ===== TRAINING =====

VOCAB_SIZE = 50000

SHARD_SIZE_MB = 100

SAVE_EVERY = 100

NUM_WORKERS = os.cpu_count()

SPECIAL_TOKENS = ["<|endoftext|>"]
