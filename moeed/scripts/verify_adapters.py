import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer
from adapters import AutoAdapterModel

CSV  = "/cta/users/moeed.rehman/OpenGap/data/alzheimer_pubmed.csv"
OUT  = "/cta/users/moeed.rehman/OpenGap/moeed/embeddings"
BASE = "allenai/specter2_base"
N    = 20

dev = "cuda" if torch.cuda.is_available() else "cpu"
df  = pd.read_csv(CSV).sort_values("pmid").reset_index(drop=True).head(N)
tok = AutoTokenizer.from_pretrained(BASE)
texts = [f"{t}{tok.sep_token}{a}" for t, a in zip(df.title, df.abstract)]

def enc(m):
    b = tok(texts, padding=True, truncation=True, max_length=512,
            return_tensors="pt", return_token_type_ids=False).to(dev)
    with torch.no_grad():
        return m(**b).last_hidden_state[:, 0, :].float().cpu().numpy()

print("--- BASE, no adapter loaded ---")
m = AutoAdapterModel.from_pretrained(BASE, use_safetensors=True).to(dev).eval()
base = enc(m); del m

print("\n--- PROXIMITY, set_active=True ---")
m = AutoAdapterModel.from_pretrained(BASE, use_safetensors=True)
m.load_adapter("allenai/specter2", source="hf", load_as="proximity", set_active=True)
print("  active_adapters:", m.active_adapters)
m.to(dev).eval()
prox_a = enc(m); del m

print("\n--- PROXIMITY, explicit set_active_adapters() ---")
m = AutoAdapterModel.from_pretrained(BASE, use_safetensors=True)
m.load_adapter("allenai/specter2", source="hf", load_as="proximity")
m.set_active_adapters("proximity")
print("  active_adapters:", m.active_adapters)
m.to(dev).eval()
prox_b = enc(m); del m

def cos(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return float((a * b).sum(1).mean())

print("\n" + "=" * 55)
print(f"base       vs set_active=True   : {cos(base, prox_a):.6f}")
print(f"base       vs explicit          : {cos(base, prox_b):.6f}")
print(f"set_active vs explicit          : {cos(prox_a, prox_b):.6f}")
print("=" * 55)
print("~1.000000 means IDENTICAL (adapter did nothing)")

saved = np.load(f"{OUT}/specter2_papers_proximity.npy")[:N]
print(f"\nsaved file vs base              : {cos(base, saved):.6f}")
print(f"saved file vs explicit          : {cos(saved, prox_b):.6f}")
