"""

Reads the paper matrices and hypothesis vectors, produces:
  results/retrieval_top5.csv        top-5 PMIDs + scores per hypothesis per config
  results/comparison_table.csv      item 6: overlap, Spearman per hypothesis
  results/novelty_scores.csv        item 7: raw, top5-mean, z-calibrated, percentile
  results/adapter_abc_overlap.csv   item 3: SPECTER2 A/B/C agreement
  results/instruction_effect.csv    item 4: instructed vs plain NV-Embed agreement
  results/corpus_level.txt          distance-matrix correlation + LOO baseline stats

"""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EMB = "/cta/users/moeed.rehman/OpenGap/moeed/embeddings"
RES = "/cta/users/moeed.rehman/OpenGap/moeed/results"
CSV = "/cta/users/moeed.rehman/OpenGap/data/alzheimer_pubmed.csv"

os.makedirs(RES, exist_ok=True)

pmids = np.load(f"{EMB}/pmid_order.npy")
df = pd.read_csv(CSV).set_index("pmid").loc[pmids].reset_index()
titles = dict(zip(df.pmid, df.title))

def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)

P = {
    "s2_prox":  unit(np.load(f"{EMB}/specter2_papers_proximity.npy")),
    "s2_adhoc": unit(np.load(f"{EMB}/specter2_papers_adhoc_query.npy")),
    "nv_512":   np.load(f"{EMB}/nvembed_papers_512.npy"),
    "nv_2048":  np.load(f"{EMB}/nvembed_papers_2048.npy"),
}
H = {
    "s2_A": unit(np.load(f"{EMB}/specter2_hyp_adhoc_query.npy")),
    "s2_B": unit(np.load(f"{EMB}/specter2_hyp_proximity.npy")),
    "nv_instr": np.load(f"{EMB}/nvembed_hyp_instructed.npy"),
    "nv_plain": np.load(f"{EMB}/nvembed_hyp_plain.npy"),
}
man = json.load(open(f"{EMB}/specter2_hyp_manifest.json"))
HIDS = man["hypothesis_ids"]

CONFIGS = {
    "A_s2_readme":    ("s2_A", "s2_prox"),
    "B_s2_samecond":  ("s2_B", "s2_prox"),
    "C_s2_qryboth":   ("s2_A", "s2_adhoc"),
    "NVi_instructed": ("nv_instr", "nv_512"),
    "NVp_samecond":   ("nv_plain", "nv_512"),
    "NVi_2048":       ("nv_instr", "nv_2048"),
}

SIM = {name: H[h] @ P[p].T for name, (h, p) in CONFIGS.items()}

rows = []
for name, S in SIM.items():
    for i, hid in enumerate(HIDS):
        order = np.argsort(-S[i])
        for rank in range(5):
            j = order[rank]
            rows.append({
                "config": name, "hypothesis": hid, "rank": rank + 1,
                "pmid": int(pmids[j]), "cosine": round(float(S[i, j]), 4),
                "title": str(titles[pmids[j]])[:100],
            })
pd.DataFrame(rows).to_csv(f"{RES}/retrieval_top5.csv", index=False)

def top5(S, i):
    return set(np.argsort(-S[i])[:5])

rows = []
for i, hid in enumerate(HIDS):
    a, b = SIM["A_s2_readme"][i], SIM["NVi_instructed"][i]
    ov = len(top5(SIM["A_s2_readme"], i) & top5(SIM["NVi_instructed"], i))
    rho = spearmanr(a, b).statistic
    rows.append({"hypothesis": hid, "top5_overlap": ov,
                 "spearman_full219": round(float(rho), 3)})
cmp_df = pd.DataFrame(rows)
cmp_df.to_csv(f"{RES}/comparison_table.csv", index=False)

iu = np.triu_indices(len(pmids), k=1)
pp_s2 = (P["s2_prox"] @ P["s2_prox"].T)[iu]
pp_nv = (P["nv_512"] @ P["nv_512"].T)[iu]
corpus_rho = spearmanr(pp_s2, pp_nv).statistic

trunc_rows = []
for i, hid in enumerate(HIDS):
    ov = len(top5(SIM["NVi_instructed"], i) & top5(SIM["NVi_2048"], i))
    rho = spearmanr(SIM["NVi_instructed"][i], SIM["NVi_2048"][i]).statistic
    trunc_rows.append({"hypothesis": hid, "overlap_512_vs_2048": ov,
                       "spearman": round(float(rho), 3)})
trunc_df = pd.DataFrame(trunc_rows)

rows = []
for i, hid in enumerate(HIDS):
    tA, tB, tC = (top5(SIM["A_s2_readme"], i), top5(SIM["B_s2_samecond"], i),
                  top5(SIM["C_s2_qryboth"], i))
    rows.append({"hypothesis": hid,
                 "A_vs_B": len(tA & tB), "A_vs_C": len(tA & tC),
                 "B_vs_C": len(tB & tC)})
pd.DataFrame(rows).to_csv(f"{RES}/adapter_abc_overlap.csv", index=False)

rows = []
for i, hid in enumerate(HIDS):
    ov = len(top5(SIM["NVi_instructed"], i) & top5(SIM["NVp_samecond"], i))
    rho = spearmanr(SIM["NVi_instructed"][i], SIM["NVp_samecond"][i]).statistic
    rows.append({"hypothesis": hid, "instr_vs_plain_overlap": ov,
                 "spearman": round(float(rho), 3)})
pd.DataFrame(rows).to_csv(f"{RES}/instruction_effect.csv", index=False)

def loo_novelty(M):
    S = M @ M.T
    np.fill_diagonal(S, -np.inf)
    return 1.0 - S.max(axis=1)

loo = {"B_s2_samecond": loo_novelty(P["s2_prox"]),
       "NVp_samecond": loo_novelty(P["nv_512"])}

rows = []
for name, S in SIM.items():
    same_cond = name in ("B_s2_samecond", "NVp_samecond")
    for i, hid in enumerate(HIDS):
        sims = S[i]
        order = np.argsort(-sims)
        mx = float(sims[order[0]])
        t5m = float(sims[order[:5]].mean())
        z = (mx - float(sims.mean())) / float(sims.std())
        row = {
            "config": name, "hypothesis": hid,
            "novelty_raw": round(1 - mx, 4),
            "novelty_top5mean": round(1 - t5m, 4),
            "z_max": round(z, 2),
            "nearest_pmid": int(pmids[order[0]]),
            "nearest_title": str(titles[pmids[order[0]]])[:80],
        }
        if same_cond:
            base = loo[name]
            row["corpus_percentile"] = round(
                100.0 * float((base < (1 - mx)).mean()), 1)
        rows.append(row)
nov_df = pd.DataFrame(rows)
nov_df.to_csv(f"{RES}/novelty_scores.csv", index=False)

W = 100
print("=" * W)
print("ITEM 6: CROSS-MODEL COMPARISON  (SPECTER2 config A vs NV-Embed instructed)")
print("=" * W)
print(cmp_df.to_string(index=False))
print(f"\ncorpus-level distance-matrix Spearman (23,871 pairs): {corpus_rho:.3f}")
print("chance baseline for top-5 overlap: ~0.11")

print()
print("=" * W)
print("TRUNCATION CONTROL: NV-Embed 512 vs 2048 (same instruction)")
print("=" * W)
print(trunc_df.to_string(index=False))

print()
print("=" * W)
print("ITEM 3: SPECTER2 ADAPTER A/B/C TOP-5 OVERLAP")
print("=" * W)
print(pd.read_csv(f"{RES}/adapter_abc_overlap.csv").to_string(index=False))

print()
print("=" * W)
print("ITEM 4: INSTRUCTION EFFECT (NV-Embed instructed vs plain)")
print("=" * W)
print(pd.read_csv(f"{RES}/instruction_effect.csv").to_string(index=False))

print()
print("=" * W)
print("ITEM 7/8: NOVELTY, PRIMARY CONFIGS")
print("=" * W)
for cfg in ("A_s2_readme", "NVi_instructed"):
    sub = nov_df[nov_df.config == cfg][
        ["hypothesis", "novelty_raw", "novelty_top5mean", "z_max",
         "nearest_pmid"]]
    print(f"\n--- {cfg} ---")
    print(sub.to_string(index=False))

print()
print("=" * W)
print("ITEM 7: SAME-CONDITION CONFIGS (scale-coherent, with corpus percentile)")
print("=" * W)
for cfg in ("B_s2_samecond", "NVp_samecond"):
    sub = nov_df[nov_df.config == cfg][
        ["hypothesis", "novelty_raw", "novelty_top5mean", "z_max",
         "corpus_percentile", "nearest_pmid"]]
    print(f"\n--- {cfg} ---")
    print(sub.to_string(index=False))
    base = loo[cfg]
    print(f"corpus LOO novelty: mean {base.mean():.3f}  "
          f"median {np.median(base):.3f}  min {base.min():.3f}  max {base.max():.3f}")

print()
print("=" * W)
print("ITEM 8: HYPOTHESIS ORDERING BY RAW NOVELTY (prediction: only U separates)")
print("=" * W)
for cfg in ("A_s2_readme", "NVi_instructed"):
    sub = nov_df[nov_df.config == cfg].sort_values("novelty_raw")
    print(f"  {cfg}: " + " < ".join(sub.hypothesis.tolist()))
print("ORDERING BY TOP5-MEAN NOVELTY (prediction: full gradient S<W<U)")
for cfg in ("A_s2_readme", "NVi_instructed"):
    sub = nov_df[nov_df.config == cfg].sort_values("novelty_top5mean")
    print(f"  {cfg}: " + " < ".join(sub.hypothesis.tolist()))

with open(f"{RES}/corpus_level.txt", "w") as f:
    f.write(f"distance_matrix_spearman: {corpus_rho:.4f}\n")
    for cfg, base in loo.items():
        f.write(f"loo_{cfg}: mean {base.mean():.4f} median {np.median(base):.4f} "
                f"min {base.min():.4f} max {base.max():.4f}\n")

print("\nAll tables written to results/")
print("DONE")
