#!/urs/bin/env python


import argparse
import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from safetensors import safe_open

# 1. Hyperparameters
batch_size = 16
block_size = 32      # Maximum context length
max_iters = 1000
learning_rate = 1e-3
n_embd = 64          # Embedding dimension
n_head = 4           # Number of attention heads
n_layer = 2          # Number of transformer blocks
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 2. Transformer Architecture
class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = nn.MultiheadAttention(n_embd, n_head, batch_first=True)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        T = x.size(1)
        causal_mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        norm_x = self.ln1(x)
        attn_out, _ = self.attn(norm_x, norm_x, norm_x, attn_mask=causal_mask)
        x = x + attn_out
        x = x + self.ffwd(self.ln2(x))
        return x

class MiniLLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

# 3. Checkpoint & Vocabulary Helpers
def load_checkpoint(path):
    """Loads weights and character vocabulary from a safetensors file."""
    with safe_open(path, framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        chars = json.loads(metadata["chars"])
    state_dict = load_file(path, device=device)
    return state_dict, chars

def save_checkpoint(model, chars, path):
    """Saves weights and embeds the character vocabulary into file metadata."""
    # Ensure tensors are contiguous on CPU before saving
    state_dict = {k: v.cpu().contiguous() for k, v in model.state_dict().items()}
    metadata = {"chars": json.dumps(chars)}
    save_file(state_dict, path, metadata=metadata)

def expand_vocab_if_needed(model, old_chars, new_text):
    """Expands embedding and output layers if new characters appear in a new text file."""
    new_unique = sorted(list(set(new_text) - set(old_chars)))
    if not new_unique:
        return old_chars

    updated_chars = old_chars + new_unique
    old_size, new_size = len(old_chars), len(updated_chars)
    print(f"Expanding vocabulary from {old_size} to {new_size} tokens...")

    with torch.no_grad():
        # Expand token embeddings
        new_tok_emb = nn.Embedding(new_size, n_embd).to(device)
        new_tok_emb.weight[:old_size] = model.token_embedding.weight
        model.token_embedding = new_tok_emb

        # Expand output linear head
        new_lm_head = nn.Linear(n_embd, new_size).to(device)
        new_lm_head.weight[:old_size] = model.lm_head.weight
        new_lm_head.bias[:old_size] = model.lm_head.bias
        model.lm_head = new_lm_head

    return updated_chars

# 4. Main CLI Logic
def main():
    parser = argparse.ArgumentParser(description="Train and run a MiniLLM with safetensors.")
    parser.add_argument("--safetensor", type=str, default="sf.safetensor", help="Path to the .safetensor checkpoint")
    parser.add_argument("--train", type=str, help="Path to a .txt file to train on")
    parser.add_argument("--generate", type=str, help="Prompt string to generate text from")
    parser.add_argument("--tokens", type=int, default=100, help="Number of new tokens to generate")
    parser.add_argument("--steps", type=int, default=max_iters, help="Training iterations")
    args = parser.parse_args()

    if not args.train and args.generate is None:
        parser.error("Please specify --train <file.txt> and/or --generate <prompt>")

    # --- TRAINING MODE ---
    if args.train:
        if not os.path.exists(args.train):
            raise FileNotFoundError(f"Training file not found: {args.train}")

        with open(args.train, "r", encoding="utf-8") as f:
            text = f.read()

        if len(text) <= block_size:
            raise ValueError(f"Training file must be longer than block_size ({block_size} chars).")

        if os.path.exists(args.safetensor):
            print(f"Loading existing weights from {args.safetensor}...")
            state_dict, chars = load_checkpoint(args.safetensor)
            model = MiniLLM(len(chars)).to(device)
            model.load_state_dict(state_dict)
            chars = expand_vocab_if_needed(model, chars, text)
        else:
            print(f"Creating new model for {args.safetensor}...")
            chars = sorted(list(set(text)))
            model = MiniLLM(len(chars)).to(device)

        stoi = {ch: i for i, ch in enumerate(chars)}
        data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        model.train()

        for step in range(args.steps):
            ix = torch.randint(len(data) - block_size, (batch_size,))
            xb = torch.stack([data[i:i+block_size] for i in ix]).to(device)
            yb = torch.stack([data[i+1:i+block_size+1] for i in ix]).to(device)

            _, loss = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            if step % 200 == 0 or step == args.steps - 1:
                print(f"Step {step} | Loss: {loss.item():.4f}")

        save_checkpoint(model, chars, args.safetensor)
        print(f"Saved updated weights to {args.safetensor}")

    # --- GENERATION MODE ---
    if args.generate is not None:
        if not os.path.exists(args.safetensor):
            raise FileNotFoundError(f"Checkpoint not found: {args.safetensor}. Train a model first.")

        state_dict, chars = load_checkpoint(args.safetensor)
        model = MiniLLM(len(chars)).to(device)
        model.load_state_dict(state_dict)
        model.eval()

        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for i, ch in enumerate(chars)}

        # Filter out any prompt characters the model hasn't seen during training
        valid_ids = [stoi[c] for c in args.generate if c in stoi]
        if not valid_ids:
            valid_ids = [0]  # Fallback to first token in vocab if prompt is completely unknown

        context = torch.tensor([valid_ids], dtype=torch.long, device=device)
        generated_ids = model.generate(context, max_new_tokens=args.tokens)[0].tolist()
        print("\nGenerated Text:\n" + "".join([itos[i] for i in generated_ids]))

if __name__ == "__main__":
    main()
