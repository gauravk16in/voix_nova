import json
import os
import sys

# Ensure project root is in path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from configs.tokenizer import TOKENIZER_PATH
from vnova.tokenizer.bpe import BPETokenizer

def inspect_tokenizer(path):
    if not os.path.exists(path):
        print(f"Error: Tokenizer not found at {path}")
        return

    with open(path, "r") as f:
        data = json.load(f)

    merges = data.get("merges", {})
    special_tokens = data.get("special_tokens", [])
    
    num_merges = len(merges)
    total_vocab = 256 + len(special_tokens) + num_merges

    print("=" * 60)
    print("TOKENIZER PROGRESS REPORT")
    print("=" * 60)
    print(f"Status:            Checkpoint Found")
    print(f"Path:              {path}")
    print(f"Total Merges:      {num_merges:,}")
    print(f"Current Vocab:     {total_vocab:,}")
    print("=" * 60)

    # Show the 10 most recently learned tokens
    print("\n[Latest 10 Merged Tokens]")
    
    # We need a temporary tokenizer instance to decode these IDs to see what they are
    temp_tok = BPETokenizer(special_tokens=special_tokens)
    # Reconstruct vocab for decoding
    # Sort merges by their new_id (the value in the dict) to reconstruct in order
    sorted_merges_for_recon = sorted(merges.items(), key=lambda x: x[1])
    for pair_str, new_id in sorted_merges_for_recon:
        pair = tuple(map(int, pair_str.split(",")))
        temp_tok.merges[pair] = int(new_id)
        temp_tok.vocab[int(new_id)] = temp_tok.vocab[pair[0]] + temp_tok.vocab[pair[1]]

    # Now show the latest 10
    latest_merges = sorted(merges.items(), key=lambda x: x[1], reverse=True)
    for i, (pair_str, new_id) in enumerate(latest_merges[:10]):
        token_bytes = temp_tok.vocab[new_id]
        token_str = token_bytes.decode("utf-8", errors="replace")
        print(f"ID {new_id}: '{token_str}' (from pair {pair_str})")

    # Demo on English text (Target Use Case)
    test_text = "The VNova project is building a high-performance LLM from scratch. This tokenizer uses BPE for efficiency."
    print("\n" + "=" * 60)
    print("ENCODING DEMO (English)")
    print("=" * 60)
    print(f"Input:  {test_text}")
    
    ids = temp_tok.encode(test_text)
    print(f"Encoded IDs: {ids}")
    print(f"Sequence Length: {len(ids)} tokens")
    
    decoded = temp_tok.decode(ids)
    print(f"Decoded: {decoded}")
    
    # Calculate compression
    raw_bytes = len(test_text.encode("utf-8"))
    compression = (1 - (len(ids) / raw_bytes)) * 100
    print(f"Compression vs Raw Bytes: {compression:.1f}%")
    
    # Highlight some English-specific merges learned so far
    print("\n[English Token Samples Learned So Far]")
    sample_count = 0
    for i, (pair_str, new_id) in enumerate(sorted_merges_for_recon):
        token_str = temp_tok.vocab[new_id].decode("utf-8", errors="replace")
        # Look for tokens that are clearly English words or common subwords
        if len(token_str) > 3 and token_str.strip().isalpha() and token_str[0] == ' ':
            print(f"  '{token_str}'")
            sample_count += 1
        if sample_count >= 10:
            break
    # 4. Token Breakdown (How it handles Unknown vs Known)
    print("\n" + "=" * 60)
    print("TOKEN BREAKDOWN (Interactive Mode)")
    print("=" * 60)
    
    # Check if user provided an argument, otherwise enter interactive loop
    if len(sys.argv) > 1:
        user_texts = [" ".join(sys.argv[1:])]
    else:
        print("Type any text below to see how the tokenizer breaks it down.")
        print("(Press Ctrl+C to exit)")
        user_texts = []
        try:
            val = input("\nEnter text: ")
            user_texts.append(val)
        except EOFError:
            pass
        except KeyboardInterrupt:
            print("\nExiting...")
            return

    for sample_phrase in user_texts:
        phrase_ids = temp_tok.encode(sample_phrase)
        
        print(f"\nPhrase: '{sample_phrase}'")
        print("-" * 30)
        for tid in phrase_ids:
            t_bytes = temp_tok.vocab.get(tid, b"??")
            t_str = t_bytes.decode("utf-8", errors="replace")
            status = "MERGED" if tid > 255 else "RAW BYTE"
            print(f"  ID {tid:4} -> '{t_str:10}' | {status}")
        
        print("-" * 30)
        decoded = temp_tok.decode(phrase_ids)
        print(f"Verified Round-trip: '{decoded}'")
    print("=" * 60)

if __name__ == "__main__":
    inspect_tokenizer(TOKENIZER_PATH)
