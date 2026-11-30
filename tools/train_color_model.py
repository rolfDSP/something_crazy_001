#!/usr/bin/env python3
"""
Train a "color name -> RGB" model and export it for the C++ ColorNamer class.

Pipeline (identical in Python and C++):
  1. Tokenize the name with the WordPiece tokenizer of the pretrained
     Hugging Face model  minishlab/potion-base-8M  (lower-case, no special tokens).
  2. Drop [UNK] tokens, average the static token embeddings (256-dim), L2-normalize.
  3. Small MLP (256 -> 256 -> 128 -> 3, ReLU) predicts R, G, B in [0, 1].

Training data: xkcd color survey (~950 names) + CSS4 colors (148 names),
both shipped with matplotlib.

Usage:
  python3 -m venv .venv && .venv/bin/pip install model2vec scikit-learn matplotlib
  .venv/bin/python tools/train_color_model.py            # writes models/color_model.bin
"""
import json
import re
import struct
from pathlib import Path

import numpy as np
from matplotlib import colors as mcolors
from model2vec import StaticModel
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor

MODEL_ID = "minishlab/potion-base-8M"
ROOT = Path(__file__).resolve().parent.parent
OUT_FILE = ROOT / "models" / "color_model.bin"
REF_FILE = ROOT / "models" / "reference_predictions.txt"
MAGIC = b"CNRGB1\0\0"


def normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


def load_color_table() -> dict[str, tuple[float, float, float]]:
    table = {}
    for name, hexval in mcolors.XKCD_COLORS.items():
        table[normalize_name(name.removeprefix("xkcd:"))] = mcolors.to_rgb(hexval)
    for name, hexval in mcolors.CSS4_COLORS.items():  # CSS wins on conflicts ("red" = 1,0,0)
        table[normalize_name(name)] = mcolors.to_rgb(hexval)
    return table


class Embedder:
    def __init__(self, model: StaticModel):
        self.tok = model.tokenizer
        self.emb = np.asarray(model.embedding, dtype=np.float32)
        self.unk_id = self.tok.token_to_id("[UNK]")

    def __call__(self, names: list[str]) -> np.ndarray:
        out = np.zeros((len(names), self.emb.shape[1]), dtype=np.float32)
        for i, enc in enumerate(self.tok.encode_batch(names, add_special_tokens=False)):
            ids = [t for t in enc.ids if t != self.unk_id]
            if ids:
                v = self.emb[ids].mean(axis=0)
                n = np.linalg.norm(v)
                out[i] = v / n if n > 0 else v
        return out


def write_str(f, s: str):
    b = s.encode("utf-8")
    f.write(struct.pack("<H", len(b)))
    f.write(b)


def main():
    model = StaticModel.from_pretrained(MODEL_ID)
    embed = Embedder(model)
    table = load_color_table()
    names = sorted(table)
    X = embed(names)
    Y = np.array([table[n] for n in names], dtype=np.float32)
    print(f"{len(names)} color names, embedding dim {X.shape[1]}")

    def make_mlp():
        return MLPRegressor(hidden_layer_sizes=(256, 128), activation="relu", alpha=1e-3,
                            learning_rate_init=1e-3, max_iter=3000, random_state=0)

    # Honest estimate of quality on names the model has never seen
    Xtr, Xte, Ytr, Yte = train_test_split(X, Y, test_size=0.15, random_state=0)
    probe = make_mlp().fit(Xtr, Ytr)
    err = np.abs(np.clip(probe.predict(Xte), 0, 1) - Yte)
    print(f"held-out mean abs error per channel: {err.mean():.3f}  (0..1 scale)")

    mlp = make_mlp().fit(X, Y)  # final model on all data

    # ---- export ----
    vocab = json.loads(model.tokenizer.to_str())["model"]["vocab"]
    id_to_tok = [None] * len(vocab)
    for tok, i in vocab.items():
        id_to_tok[i] = tok
    assert all(t is not None for t in id_to_tok)

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(id_to_tok)))
        for t in id_to_tok:
            write_str(f, t)
        f.write(struct.pack("<II", embed.unk_id, embed.emb.shape[1]))
        f.write(embed.emb.astype("<f4").tobytes())
        f.write(struct.pack("<I", len(mlp.coefs_)))
        for W, b in zip(mlp.coefs_, mlp.intercepts_):  # sklearn W: (in, out)
            n_in, n_out = W.shape
            f.write(struct.pack("<II", n_in, n_out))
            f.write(np.ascontiguousarray(W.T).astype("<f4").tobytes())  # stored (out, in)
            f.write(b.astype("<f4").tobytes())
        f.write(struct.pack("<I", len(names)))
        for n in names:
            write_str(f, n)
            f.write(struct.pack("<3f", *table[n]))
    print(f"wrote {OUT_FILE} ({OUT_FILE.stat().st_size / 1e6:.1f} MB)")

    # Reference outputs of the *network* (no table lookup) for verifying the C++ port
    probes = ["red", "dusty sunset orange", "swamp green", "Ocean-Blue", "blood", "café au lait",
              "pale pink", "dark night sky", "fresh grass", "xyzzy"]
    P = np.clip(mlp.predict(embed(probes)), 0, 1)
    with open(REF_FILE, "w") as f:
        for n, (r, g, b) in zip(probes, P):
            f.write(f"{n}\t{r:.6f}\t{g:.6f}\t{b:.6f}\n")
            print(f"  {n:22s} -> ({r:.3f}, {g:.3f}, {b:.3f})")


if __name__ == "__main__":
    main()
