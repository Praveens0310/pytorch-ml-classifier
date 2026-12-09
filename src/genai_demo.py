"""Tiny character-level language-model demo (real code, small scale).

This is a learning demo for the Generative AI interest in the YellowSense
JD — NOT a production LLM. It trains a small character-level GRU on the
short description text bundled with the breast-cancer dataset
(``sklearn.datasets.load_breast_cancer().DESCR``, a real text that ships
with the dataset) and then samples a few characters of generated text.
It runs in seconds on CPU and exists to show the mechanics — tokenise
characters, predict the next character, sample — not to produce useful
prose. The generated output is expected to be gibberish; the point is the
training loop, not the text.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer


def build_corpus() -> str:
    text = load_breast_cancer().DESCR
    # Keep it small and ASCII-clean so the demo stays fast on CPU.
    text = "".join(c for c in text if ord(c) < 128)
    return text


class CharGRU(nn.Module):
    def __init__(self, vocab_size: int, hidden: int = 64):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, 32)
        self.gru = nn.GRU(32, hidden, batch_first=True)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, x, h=None):
        emb = self.embed(x)
        out, h = self.gru(emb, h)
        return self.head(out), h


def train_char_model(text: str, seq_len: int = 40, epochs: int = 3,
                     hidden: int = 64, seed: int = 42):
    torch.manual_seed(seed)
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    ids = np.array([stoi[c] for c in text], dtype=np.int64)

    model = CharGRU(len(chars), hidden=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()

    n = len(ids) - seq_len
    losses = []
    for _ in range(epochs):
        perm = np.random.permutation(n)
        epoch_loss = 0.0
        for start in perm[::64]:  # mini-batches of 64 sequences
            idx = perm[start:start + 64]
            xb = torch.tensor(
                np.stack([ids[i:i + seq_len] for i in idx])
            )
            yb = torch.tensor(
                np.stack([ids[i + 1:i + seq_len + 1] for i in idx])
            )
            opt.zero_grad()
            logits, _ = model(xb)
            loss = loss_fn(
                logits.reshape(-1, len(chars)), yb.reshape(-1)
            )
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
        losses.append(epoch_loss / max(1, len(perm[::64])))

    return model, stoi, itos, losses


def sample(model, stoi, itos, seed_text: str = "The ", length: int = 120,
           temperature: float = 1.0) -> str:
    model.eval()
    ids = [stoi.get(c, 0) for c in seed_text]
    hidden = None
    out = list(seed_text)
    with torch.no_grad():
        for _ in range(length):
            x = torch.tensor([ids[-1:]])
            logits, hidden = model(x, hidden)
            probs = torch.softmax(logits[0, -1] / temperature, dim=-1)
            nxt = int(torch.multinomial(probs, 1).item())
            ids.append(nxt)
            out.append(itos[nxt])
    return "".join(out)


if __name__ == "__main__":
    torch.manual_seed(42)
    corpus = build_corpus()
    print(f"corpus: {len(corpus)} chars, {len(set(corpus))} unique chars")
    model, stoi, itos, losses = train_char_model(corpus)
    print("epoch losses:", [round(v, 3) for v in losses])
    print("--- sample ---")
    print(sample(model, stoi, itos))
