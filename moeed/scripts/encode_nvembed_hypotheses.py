"""
Encode the six hypotheses under NV-Embed-v2.

Configurations:
  instructed   - NFCorpus instruction template, primary (matches item 4)
  uninstructed - empty instruction, same condition as papers -> scale-coherent,
                 used for the corpus-baseline novelty percentile

Run in: conda activate nvembed
"""
import json
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

OUT = "/cta/users/moeed.rehman/OpenGap/moeed/embeddings"
MODEL = "nvidia/NV-Embed-v2"
INSTRUCTION = ("Instruct: Given a question, retrieve relevant documents that "
               "answer the question\nQuery: ")

HYPOTHESES = {
    "S1": "Does donepezil improve cognitive function in patients with mild to moderate Alzheimer's disease?",
    "S2": "Do cerebrospinal fluid biomarkers predict cognitive decline in patients with Alzheimer's disease?",
    "S3": "Do anti-amyloid monoclonal antibodies slow cognitive decline in early Alzheimer's disease?",
    "W1": "Do GLP-1 receptor agonists such as liraglutide slow cognitive decline in Alzheimer's disease?",
    "W2": "Does aerobic exercise reduce the rate of cognitive decline in older adults with Alzheimer's disease?",
    "U":  "Could antiviral treatment targeting herpes simplex virus slow the progression of Alzheimer's disease?",
}

ids = list(HYPOTHESES.keys())
texts = [HYPOTHESES[k] for k in ids]

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
print(f"{len(texts)} hypotheses")
for k in ids:
    n = len(tok.encode(INSTRUCTION + HYPOTHESES[k]))
    print(f"  {k}: {n} tokens (with instruction)")

model = AutoModel.from_pretrained(MODEL, trust_remote_code=True,
                                  torch_dtype=torch.bfloat16, device_map="cuda")
model.eval()
print(f"model loaded, {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

with torch.no_grad():
    emb_instructed = model.encode(texts, instruction=INSTRUCTION, max_length=512)
emb_instructed = emb_instructed.float().cpu().numpy()

with torch.no_grad():
    emb_plain = model.encode(texts, instruction="", max_length=512)
emb_plain = emb_plain.float().cpu().numpy()

print(f"\ninstructed   shape {emb_instructed.shape}  norms {np.linalg.norm(emb_instructed,axis=1).round(4)}")
print(f"uninstructed shape {emb_plain.shape}  norms {np.linalg.norm(emb_plain,axis=1).round(4)}")

np.save(f"{OUT}/nvembed_hyp_instructed.npy", emb_instructed)
np.save(f"{OUT}/nvembed_hyp_plain.npy", emb_plain)
json.dump(
    {"hypothesis_ids": ids, "hypothesis_text": HYPOTHESES,
     "instruction": INSTRUCTION,
     "configs": {"instructed": "nvembed_hyp_instructed.npy",
                 "plain": "nvembed_hyp_plain.npy"}},
    open(f"{OUT}/nvembed_hyp_manifest.json", "w"), indent=2)
print("\nDONE")
