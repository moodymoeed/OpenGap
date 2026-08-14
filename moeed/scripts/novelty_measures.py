"""
Alternative novelty measures, side experiment.

The brief's formula is Novelty = 1 - max similarity. This compares it against
three alternatives, using the six hypotheses' known corpus coverage as ground
truth:

  A  top-k mean          1 - mean(top-k sims), swept over k
  B  coverage density    1 - fraction of corpus above a percentile threshold
  C  local density       same as A, reported at k=10 and k=20
  D  centroid distance   1 - sim(hypothesis, mean paper vector)

k=1 in measure A IS the brief's formula, so the sweep contains it as a special
case rather than replacing it.

Only same-condition configurations are used (hypothesis and paper encoded under
matching conditions), because measures B and D compare hypothesis-to-paper
similarities against paper-to-paper similarities, which requires one scale.

"""
import json
import os
import numpy as np
import pandas as pd

EMB = "/cta/users/moeed.rehman/OpenGap/moeed/embeddings"
RES = "/cta/users/moeed.rehman/OpenGap/moeed/results"
FIG = "/cta/users/moeed.rehman/OpenGap/moeed/figures"
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# corpus coverage: papers whose title/abstract/tags match each hypothesis topic.
# measured by keyword search in item 8, used here as the reference ordering.
COVERAGE = {"S1": 48, "S2": 57, "S3": 37, "W1": 7, "W2": 3, "U": 0}

def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)

man = json.load(open(f"{EMB}/specter2_hyp_manifest.json"))
HIDS = man["hypothesis_ids"]

# same-condition pairs only
CONFIGS = {
    "SPECTER2_proximity": (
        unit(np.load(f"{EMB}/specter2_hyp_proximity.npy")),
        unit(np.load(f"{EMB}/specter2_papers_proximity.npy")),
    ),
    "NVEmbed_uninstructed": (
        np.load(f"{EMB}/nvembed_hyp_plain.npy"),
        np.load(f"{EMB}/nvembed_papers_512.npy"),
    ),
}

KS = [1, 2, 3, 5, 10, 20]
PCTS = [90, 95, 99]

rows, curves = [], []

for cfg, (Hm, Pm) in CONFIGS.items():
    S = Hm @ Pm.T                       # (6, 219) hypothesis-to-paper
    PP = Pm @ Pm.T                      # (219, 219) paper-to-paper
    iu = np.triu_indices(PP.shape[0], k=1)
    pp_flat = PP[iu]
    thresholds = {p: float(np.percentile(pp_flat, p)) for p in PCTS}
    centroid = Pm.mean(axis=0)
    centroid = centroid / np.linalg.norm(centroid)

    print(f"\n{'='*78}")
    print(f"{cfg}")
    print(f"{'='*78}")
    print("paper-to-paper similarity percentiles used as 'close' thresholds:")
    for p, t in thresholds.items():
        print(f"   p{p}: {t:.4f}")

    for i, hid in enumerate(HIDS):
        sims = np.sort(S[i])[::-1]
        row = {"config": cfg, "hypothesis": hid, "coverage": COVERAGE[hid]}

        # A / C: top-k mean, k=1 is the brief's formula
        for k in KS:
            row[f"topk_{k}"] = round(float(1 - sims[:k].mean()), 4)
            curves.append({"config": cfg, "hypothesis": hid, "k": k,
                           "novelty": float(1 - sims[:k].mean())})

        # B: coverage density at each percentile threshold
        for p, t in thresholds.items():
            frac = float((S[i] > t).mean())
            row[f"density_p{p}"] = round(1 - frac, 4)
            row[f"n_above_p{p}"] = int((S[i] > t).sum())

        # D: centroid distance
        row["centroid"] = round(float(1 - S[i] @ np.zeros(0).sum()
                                      if False else 1 - float(Hm[i] @ centroid)), 4)

        # slope diagnostic: how much does widening the window change the score
        row["slope_k1_to_k10"] = round(row["topk_10"] - row["topk_1"], 4)
        rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(f"{RES}/novelty_measures.csv", index=False)
pd.DataFrame(curves).to_csv(f"{RES}/novelty_k_curves.csv", index=False)

# ---------- how well does each measure recover the coverage ordering? ----------
def ordering(vals):
    return [HIDS[j] for j in np.argsort(vals)]

truth = ordering([-COVERAGE[h] for h in HIDS])   # most covered first

print(f"\n{'='*78}")
print("COVERAGE (ground truth, most covered first)")
print(f"{'='*78}")
print("   " + " > ".join(f"{h}({COVERAGE[h]})" for h in truth))

from scipy.stats import spearmanr
cov = np.array([COVERAGE[h] for h in HIDS], dtype=float)

for cfg in CONFIGS:
    sub = df[df.config == cfg].set_index("hypothesis").loc[HIDS]
    print(f"\n{'='*78}")
    print(f"{cfg}: novelty ordering under each measure (least novel first)")
    print(f"{'='*78}")
    measures = ([f"topk_{k}" for k in KS]
                + [f"density_p{p}" for p in PCTS] + ["centroid"])
    for m in measures:
        v = sub[m].values
        rho = spearmanr(cov, v).statistic
        tag = " <-- BRIEF'S FORMULA" if m == "topk_1" else ""
        print(f"  {m:14s} rho_vs_coverage {rho:+.3f}   "
              + " < ".join(ordering(v)) + tag)

    print(f"\n  slope k=1 -> k=10 (large slope = one isolated close paper):")
    for h in HIDS:
        print(f"    {h:3s} coverage {COVERAGE[h]:3d}  "
              f"k1 {sub.loc[h,'topk_1']:.4f}  k10 {sub.loc[h,'topk_10']:.4f}  "
              f"slope {sub.loc[h,'slope_k1_to_k10']:+.4f}")

# ---------- figure ----------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cu = pd.DataFrame(curves)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
    for ax, cfg in zip(axes, CONFIGS):
        for h in HIDS:
            d = cu[(cu.config == cfg) & (cu.hypothesis == h)].sort_values("k")
            ax.plot(d.k, d.novelty, marker="o",
                    label=f"{h} (n={COVERAGE[h]})")
        ax.set_xscale("log"); ax.set_xticks(KS)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("k (k=1 is the brief's max-similarity formula)")
        ax.set_ylabel("novelty = 1 - mean(top-k similarity)")
        ax.set_title(cfg)
        ax.grid(alpha=.3)
    axes[-1].legend(fontsize=8, loc="best")
    plt.tight_layout()
    plt.savefig(f"{FIG}/novelty_vs_k.png", dpi=150)
    print(f"\nfigure written to figures/novelty_vs_k.png")
except Exception as e:
    print(f"\n(figure skipped: {e})")

print("\ntables written to results/novelty_measures.csv and novelty_k_curves.csv")
print("DONE")
