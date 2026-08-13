import numpy as np

OUT = "/cta/users/moeed.rehman/OpenGap/moeed/embeddings"
E = np.load(f"{OUT}/specter2_papers_proximity.npy")
q = E[0]                                   # paper 0 as a stand-in query

En = E / np.linalg.norm(E, axis=1, keepdims=True)
qn = q / np.linalg.norm(q)

cos_raw = (E @ q) / (np.linalg.norm(E, axis=1) * np.linalg.norm(q))
l2_raw  = np.linalg.norm(E - q,   axis=1)
l2_norm = np.linalg.norm(En - qn, axis=1)

r_cos     = np.argsort(-cos_raw)[:10]
r_l2_raw  = np.argsort(l2_raw)[:10]
r_l2_norm = np.argsort(l2_norm)[:10]

print("cosine top-10          :", r_cos)
print("L2 unnormalised top-10 :", r_l2_raw)
print("L2 normalised top-10   :", r_l2_norm)
print()
print("cosine == L2-normalised :", np.array_equal(r_cos, r_l2_norm), " <-- must be True")
print("cosine == L2-raw        :", np.array_equal(r_cos, r_l2_raw))

n = np.linalg.norm(E, axis=1)
print(f"\nSPECTER2 norm range: {n.min():.2f} to {n.max():.2f}  (spread {100*(n.max()/n.min()-1):.1f}%)")

V = np.load(f"{OUT}/nvembed_papers_512.npy")
nv = np.linalg.norm(V, axis=1)
print(f"NV-Embed norm range: {nv.min():.6f} to {nv.max():.6f}")
