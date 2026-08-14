"""
Encode the six hypotheses under SPECTER2, in every configuration needed for
items 3, 6, 7 and 8.

Configurations:
  A - adhoc_query adapter (README-prescribed, primary)
  B - proximity adapter   (same condition as papers -> scale-coherent, used for
                            the corpus-baseline novelty percentile)
  C - not needed here: C uses adhoc_query on papers too, which is already saved
      as specter2_papers_adhoc_query.npy. Only the hypothesis side needs A and B.

Run in: conda activate opengap
"""
import json
import numpy as np
import torch
from transformers import AutoTokenizer
from adapters import AutoAdapterModel

OUT = "/cta/users/moeed.rehman/OpenGap/moeed/embeddings"
BASE = "allenai/specter2_base"

HYPOTHESES = {
    "S1": "Does donepezil improve cognitive function in patients with mild to moderate Alzheimer's disease?",
    "S2": "Do cerebrospinal fluid biomarkers predict cognitive decline in patients with Alzheimer's disease?",
    "S3": "Do anti-amyloid monoclonal antibodies slow cognitive decline in early Alzheimer's disease?",
    "W1": "Do GLP-1 receptor agonists such as liraglutide slow cognitive decline in Alzheimer's disease?",
    "W2": "Does aerobic exercise reduce the rate of cognitive decline in older adults with Alzheimer's disease?",
    "U":  "Could antiviral treatment targeting herpes simplex virus slow the progression of Alzheimer's disease?",
}

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(BASE)
ids = list(HYPOTHESES.keys())
texts = [HYPOTHESES[k] for k in ids]

print(f"device: {dev}")
print(f"{len(texts)} hypotheses")
for k in ids:
    n = len(tok.encode(HYPOTHESES[k]))
    print(f"  {k}: {n} tokens")

def encode(adapter_hf, name):
    m = AutoAdapterModel.from_pretrained(BASE, use_safetensors=True)
    m.load_adapter(adapter_hf, source="hf", load_as=name, set_active=True)
    m.to(dev).eval()
    b = tok(texts, padding=True, truncation=True, max_length=512,
            return_tensors="pt", return_token_type_ids=False).to(dev)
    with torch.no_grad():
        e = m(**b).last_hidden_state[:, 0, :].float().cpu().numpy()
    del m
    if dev == "cuda":
        torch.cuda.empty_cache()
    return e

print("\nEncoding with adhoc_query (configuration A, primary hypothesis side)")
emb_A = encode("allenai/specter2_adhoc_query", "adhoc_query")
print(f"  shape {emb_A.shape}, norms {np.linalg.norm(emb_A,axis=1).round(2)}")

print("\nEncoding with proximity (configuration B, scale-coherent with papers)")
emb_B = encode("allenai/specter2", "proximity")
print(f"  shape {emb_B.shape}, norms {np.linalg.norm(emb_B,axis=1).round(2)}")

np.save(f"{OUT}/specter2_hyp_adhoc_query.npy", emb_A)
np.save(f"{OUT}/specter2_hyp_proximity.npy", emb_B)
json.dump(
    {"hypothesis_ids": ids, "hypothesis_text": HYPOTHESES,
     "configs": {"adhoc_query": "specter2_hyp_adhoc_query.npy",
                 "proximity": "specter2_hyp_proximity.npy"}},
    open(f"{OUT}/specter2_hyp_manifest.json", "w"), indent=2)
print("\nDONE")
