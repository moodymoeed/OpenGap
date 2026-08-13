import json, time, hashlib, numpy as np, pandas as pd, torch
from transformers import AutoModel, AutoTokenizer

CSV = "/cta/users/moeed.rehman/OpenGap/data/alzheimer_pubmed.csv"
OUT = "/cta/users/moeed.rehman/OpenGap/moeed/embeddings"
MODEL = "nvidia/NV-Embed-v2"

df = pd.read_csv(CSV).sort_values("pmid").reset_index(drop=True)
texts = [f"{t} {a}" for t, a in zip(df.title, df.abstract)]
print(f"{len(df)} papers, sorted by pmid")

sha = hashlib.sha256(open(CSV, "rb").read()).hexdigest()
print(f"csv sha256: {sha[:16]}...")

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
n = [len(tok.encode(t)) for t in texts]
stats = {"mean": float(np.mean(n)), "median": int(np.median(n)),
         "max": int(max(n)), "over_512": int(sum(x > 512 for x in n)),
         "over_2048": int(sum(x > 2048 for x in n))}
print("\nMISTRAL BPE TOKEN COUNTS")
print(f"  mean {stats['mean']:.0f} | median {stats['median']} | max {stats['max']}")
print(f"  over 512:  {stats['over_512']}/{len(n)} ({100*stats['over_512']/len(n):.1f}%)")
print(f"  over 2048: {stats['over_2048']}/{len(n)}")

model = AutoModel.from_pretrained(MODEL, trust_remote_code=True,
                                  torch_dtype=torch.bfloat16, device_map="cuda")
model.eval()
print(f"\nmodel loaded, {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

def encode(texts, max_length, batch_size):
    out = []
    t0 = time.time()
    for i in range(0, len(texts), batch_size):
        with torch.no_grad():
            e = model.encode(texts[i:i+batch_size], instruction="",
                             max_length=max_length)
        out.append(e.float().cpu().numpy())
        if i % 40 == 0:
            print(f"  {i}/{len(texts)}  ({time.time()-t0:.0f}s)", flush=True)
    return np.vstack(out), time.time() - t0

for ml, bs, tag in [(512, 4, "512"), (2048, 2, "2048")]:
    print(f"\nENCODING at max_length={ml}")
    emb, dt = encode(texts, ml, bs)
    assert emb.shape == (len(df), 4096), emb.shape
    assert not np.isnan(emb).any()
    np.save(f"{OUT}/nvembed_papers_{tag}.npy", emb)
    print(f"  saved {emb.shape} in {dt:.0f}s")
    print(f"  norms: min {np.linalg.norm(emb,axis=1).min():.4f} "
          f"max {np.linalg.norm(emb,axis=1).max():.4f}")
    torch.cuda.empty_cache()

np.save(f"{OUT}/pmid_order.npy", df.pmid.values)
json.dump({"model": MODEL, "instruction": "", "dtype": "bfloat16",
           "n_papers": len(df), "dim": 4096, "csv_sha256": sha,
           "token_stats": stats, "row_order": "pmid ascending"},
          open(f"{OUT}/nvembed_manifest.json", "w"), indent=2)
print("\nDONE")
