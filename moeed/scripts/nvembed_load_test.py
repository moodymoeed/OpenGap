import time, inspect, torch, numpy as np
from transformers import AutoModel

MODEL = "nvidia/NV-Embed-v2"

print("=" * 60)
print("STAGE 1: environment")
print("=" * 60)
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0))
print("bf16 supported:", torch.cuda.is_bf16_supported())

print()
print("=" * 60)
print("STAGE 2: loading model (this downloads ~16GB on first run)")
print("=" * 60)
t0 = time.time()
model = AutoModel.from_pretrained(
    MODEL,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="cuda",
)
model.eval()
print(f"loaded in {time.time()-t0:.1f}s")
print(f"peak GPU mem: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
print(f"total GPU mem: {torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB")

print()
print("=" * 60)
print("STAGE 3: encode() signature")
print("=" * 60)
try:
    print(inspect.signature(model.encode))
except Exception as e:
    print("could not inspect .encode:", e)
    print("available methods:", [m for m in dir(model) if not m.startswith("_")])

print()
print("=" * 60)
print("STAGE 4: encode 5 documents (no instruction)")
print("=" * 60)
docs = [
    "Donanemab in Early Alzheimer's Disease. A hallmark of Alzheimer's disease is the accumulation of amyloid-beta peptide.",
    "Cholinesterase inhibitors for mild cognitive impairment: a randomized double-blind placebo-controlled trial.",
    "Plasma p-tau217 as a biomarker for Alzheimer's disease diagnosis in a memory clinic cohort.",
    "Aerobic exercise intervention and cognitive decline in older adults at risk of dementia.",
    "Gut microbiome composition in patients with mild to moderate Alzheimer's dementia.",
]
t0 = time.time()
with torch.no_grad():
    emb = model.encode(docs, instruction="", max_length=512)
dt = time.time() - t0

emb = emb.float().cpu().numpy() if torch.is_tensor(emb) else np.asarray(emb)
print(f"encoded {len(docs)} docs in {dt:.2f}s  ({dt/len(docs):.2f}s/doc)")
print("shape:", emb.shape, "  <-- expect (5, 4096)")
print("dtype:", emb.dtype)
print("NaN present:", bool(np.isnan(emb).any()))
print("vector norms:", np.round(np.linalg.norm(emb, axis=1), 4))
print("  (all ~1.0 => model normalises internally)")

n = emb / np.linalg.norm(emb, axis=1, keepdims=True)
sim = n @ n.T
print()
print("pairwise cosine (off-diagonal should NOT all be ~1.0):")
print(np.round(sim, 3))

print()
print("=" * 60)
print("STAGE 5: encode a query WITH instruction")
print("=" * 60)
instr = "Instruct: Given a question, retrieve relevant documents that answer the question\nQuery: "
q = ["Is aerobic exercise associated with reduced cognitive decline in Alzheimer's disease?"]
with torch.no_grad():
    qe = model.encode(q, instruction=instr, max_length=512)
qe = qe.float().cpu().numpy() if torch.is_tensor(qe) else np.asarray(qe)
qn = qe / np.linalg.norm(qe, axis=1, keepdims=True)
print("query shape:", qe.shape)
print("query->doc cosines:", np.round((qn @ n.T)[0], 4))
print("  (doc 4 = the exercise paper, should rank highest)")

print()
print(f"FINAL peak GPU mem: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
print("ALL STAGES COMPLETE")
