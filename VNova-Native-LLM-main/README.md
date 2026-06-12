# VNova Native LLM - Project Handbook

This repository is the core source for the VNova Native LLM project. It follows a modular, production-ready structure designed for scalability from tokenization to full model training.

## 🏗 Directory Structure & Conventions

Adhere to this structure when adding new modules or scripts:

```text
src/
├── vnova/                  # Core Library (Logic only, no global state)
│   ├── tokenizer/          # BPE Tokenization modules
│   │   ├── bpe.py          # Main BPETokenizer class
│   │   ├── counter.py      # Optimized pair counting (Bit-packing)
│   │   ├── merger.py       # Vectorized merge application
│   │   └── pretokenize.py  # Text-to-NumPy shard conversion
│   └── utils/              # Shared helper functions
│       └── filesystem.py   # I/O and directory management
├── configs/                # Hyperparameters & Path configurations
│   └── tokenizer.py        # Tokenizer-specific settings
├── scripts/                # Entry points (Execution scripts)
│   └── train_tokenizer.py  # Main script to run BPE training
├── pyproject.toml          # Dependency definitions (managed by uv)
└── README.md               # This handbook
```

### 📋 File Responsibilities
- **`vnova/`**: Contains the "brain" of the project. No script in here should have hardcoded paths or be executed directly as a main script.
- **`configs/`**: Centralized place for all paths and parameters. **Change paths here**, not in the core logic.
- **`scripts/`**: Thin wrappers that import from `vnova` and `configs` to execute specific tasks.

---

## 🚀 Getting Started

### 1. Environment Setup
We use `uv` for lightning-fast dependency management.
```bash
# Install dependencies and the vnova package in editable mode
uv sync
```

### 2. Running the BPE Tokenizer Training
To start the training process (which will automatically pick up existing shards or start pre-tokenization if needed):

```bash
# Run from the 'src' directory
uv run scripts/train_tokenizer.py
```

---

## 🛠 Operational Workflow

### To Add a New Feature (e.g., Model Architecture):
1.  **Logic**: Create `vnova/model/transformer.py`.
2.  **Config**: Add `configs/model.py` for layer counts, hidden dims, etc.
3.  **Script**: Create `scripts/train_model.py` to orchestrate the training.

### To Update Paths:
Modify `src/configs/tokenizer.py`. It is currently configured to look for the corpus at:
`/home/sicrnsit/projects/VN_LLM/datasets/cleaned/cleaned_corpus.txt`

---

## 📈 Current Status: Tokenizer
- **Pre-tokenization**: Status checked. The system detects existing shards in `datasets/cleaned/tokenizer_workspace/pretokenized/`.
- **BPE Loop**: Ready to run. It uses NumPy vectorization and multiprocessing for performance.
