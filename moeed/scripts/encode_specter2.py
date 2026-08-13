import json, time, hashlib, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer
from adapters import AutoAdapterModel

CSV = "/cta/users/moeed.rehman/OpenGap/data/alzheimer_pubmed.csv"
OUT = "/cta/users/moeed.rehman/OpenGap/moeed/embeddings"
BASE = "allenai/specter2_base"
ADAPTERS = {"proximity": "allenai/specter2",
            "adhoc_query": "allenai/specter2_adhoc_query"}

dev = "cuda" if torch.cuda.is_available() else "cpu"
df = pd.read_csv(CSV).sort_values("pmid").reset_index(drop=True)
sha = hashlib.sha256(open(CSV, "rb").read()).hexdigest()
print(f"{len(df)} papers | device {dev} | csv {sha[:16]}...")

tok = AutoTokenizer.from_pretrained(BASE)
texts = [f"{t}{tok.sep_token}{a}" for t, a in zip(df.title, df.abstract)]

n = [len(tok.encode(t)) for t in texts]
stats = {"mean": float(np.mean(n)), "median": int(np.median(n)),
         "max": int(max(n)), "over_512": int(sum(x > 512 for x in n))}
print("\nSCIBERT WORDPIECE TOKEN COUNTS")
print(f"  mean {stats['mean']:.0f} | median {stats['median']} | max {stats['max']}")
print(f"  over 512: {stats['over_512']}/{len(n)} ({100*stats['over_512']/len(n):.1f}%)")

def run(adapter_hf, name):
    m = AutoAdapterModel.from_pretrained(BASE, use_safetensors=True)
    m.load_adapter(adapter_hf, source="hf", load_as=name, set_active=True)
    m.to(dev).eval()
    out, t0 = [], time.time()
    for i in range(0, len(texts), 16):
        b = tok(texts[i:i+16], padding=True, truncation=True,
                max_length=512, return_tensors="pt",
                return_token_type_ids=False).to(dev)
        with torch.no_grad():
            o = m(**b).last_hidden_state[:, 0, :]
        out.append(o.float().cpu().numpy())
    del m
    if dev == "cuda":
        torch.cuda.empty_cache()
    return np.vstack(out), time.time() - t0

for name, hf in ADAPTERS.items():
    print(f"\nENCODING with {name} ({hf})")
    emb, dt = run(hf, name)
    assert emb.shape == (len(df), 768), emb.shape
    assert not np.isnan(emb).any()
    np.save(f"{OUT}/specter2_papers_{name}.npy", emb)
    nrm = np.linalg.norm(emb, axis=1)
    print(f"  saved {emb.shape} in {dt:.0f}s")
    print(f"  norms: min {nrm.min():.2f} max {nrm.max():.2f}  <-- NOT 1.0")

json.dump({"base": BASE, "adapters": ADAPTERS, "max_length": 512,
           "pooling": "CLS", "n_papers": len(df), "dim": 768,
           "csv_sha256": sha, "token_stats": stats,
           "row_order": "pmid ascending"},
          open(f"{OUT}/specter2_manifest.json", "w"), indent=2)
print("\nDONE")
