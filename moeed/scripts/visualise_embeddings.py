"""
Item 9: visualisation of the paper embedding space.

Produces a 2 by 2 figure, rows are SPECTER2 and NV-Embed, columns are
coloured by topic group and by publication era, plus silhouette scores
in both the 2D projection and the original high-dimensional space, so
that any visible structure can be checked rather than eyeballed.

"""
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
import umap

EMB = "/cta/users/moeed.rehman/OpenGap/moeed/embeddings"
FIG = "/cta/users/moeed.rehman/OpenGap/moeed/figures"
RES = "/cta/users/moeed.rehman/OpenGap/moeed/results"
CSV = "/cta/users/moeed.rehman/OpenGap/data/alzheimer_pubmed.csv"

import os
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

pmids = np.load(f"{EMB}/pmid_order.npy")
df = pd.read_csv(CSV).set_index("pmid").loc[pmids].reset_index()

def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)

S2 = unit(np.load(f"{EMB}/specter2_papers_proximity.npy"))
S2_adhoc = unit(np.load(f"{EMB}/specter2_papers_adhoc_query.npy"))
NV = np.load(f"{EMB}/nvembed_papers_512.npy")

# --- topic labels, reused keyword groups from item 8, priority order ---
blob = (df.title.astype(str) + " " + df.abstract.astype(str) + " "
        + df.mesh_terms.astype(str)).str.lower()

TOPIC_GROUPS = [
    ("Donepezil/ChEI", r"donepezil|cholinesterase|rivastigmine|galantamine|tacrine"),
    ("Anti-amyloid mAb", r"donanemab|lecanemab|aducanumab|solanezumab|bapineuzumab|gantenerumab|crenezumab"),
    ("GLP-1 agonist", r"liraglutide|semaglutide|exenatide|glp-1"),
    ("Aerobic exercise", r"aerobic|physical activity|exercise training|exercise interven"),
    ("CSF biomarker", r"cerebrospinal|\bcsf\b"),
]

def assign_topic(text):
    for name, pattern in TOPIC_GROUPS:
        if re.search(pattern, text):
            return name
    return "Unclassified"

df["topic"] = blob.apply(assign_topic)
print("Topic label counts:")
print(df.topic.value_counts().to_string())

# --- era labels, same bins as item 1 / Selim's split ---
df["era"] = pd.cut(df.year, [1984, 2009, 2021, 2026],
                    labels=["1985-2009", "2010-2021", "2022-2026"])
print("\nEra label counts:")
print(df.era.value_counts().sort_index().to_string())

# --- UMAP, fixed seed for reproducibility ---
def project(M):
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42,
                        metric="cosine")
    return reducer.fit_transform(M)

print("\nRunning UMAP on SPECTER2 (768 dim -> 2 dim)")
coords_s2 = project(S2)
print("Running UMAP on SPECTER2 adhoc_query (768 dim -> 2 dim)")
coords_s2adhoc = project(S2_adhoc)
print("Running UMAP on NV-Embed (4096 dim -> 2 dim)")
coords_nv = project(NV)

# --- silhouette, both in 2D projection and original high-dim space ---
def sil(coords_2d, high_dim, labels):
    mask = labels != "Unclassified"
    if mask.sum() < 10 or labels[mask].nunique() < 2:
        return None, None
    s2d = silhouette_score(coords_2d[mask], labels[mask])
    shd = silhouette_score(high_dim[mask], labels[mask], metric="cosine")
    return s2d, shd

results = []
for model_name, coords, high_dim in [("SPECTER2-proximity", coords_s2, S2),
                                      ("SPECTER2-adhoc_query", coords_s2adhoc, S2_adhoc),
                                      ("NV-Embed", coords_nv, NV)]:
    for label_name, labels in [("topic", df.topic), ("era", df.era.astype(str))]:
        s2d, shd = sil(coords, high_dim, labels)
        results.append({"model": model_name, "colouring": label_name,
                        "silhouette_2D": round(s2d, 4) if s2d is not None else None,
                        "silhouette_highdim": round(shd, 4) if shd is not None else None})

res_df = pd.DataFrame(results)
res_df.to_csv(f"{RES}/silhouette_scores.csv", index=False)
print("\n" + "=" * 70)
print("SILHOUETTE SCORES  (higher = labelled groups sit apart more cleanly)")
print("negative values mean points of the same label are, on average,")
print("closer to a different label's points than to their own")
print("=" * 70)
print(res_df.to_string(index=False))

# --- save coordinates for reproducibility ---
coord_df = pd.DataFrame({
    "pmid": pmids, "year": df.year, "topic": df.topic, "era": df.era.astype(str),
    "s2_x": coords_s2[:, 0], "s2_y": coords_s2[:, 1],
    "nv_x": coords_nv[:, 0], "nv_y": coords_nv[:, 1],
})
coord_df.to_csv(f"{RES}/umap_coordinates.csv", index=False)

# --- figure ---
fig, axes = plt.subplots(3, 2, figsize=(13, 16))

topic_colors = dict(zip(df.topic.unique(),
                        plt.cm.tab10(np.linspace(0, 1, df.topic.nunique()))))
era_colors = {"1985-2009": "#4477AA", "2010-2021": "#CCBB44", "2022-2026": "#EE6677"}

for row, (model_name, coords) in enumerate([("SPECTER2-proximity", coords_s2),
                                             ("SPECTER2-adhoc_query", coords_s2adhoc),
                                             ("NV-Embed", coords_nv)]):
    ax = axes[row, 0]
    for t in sorted(df.topic.unique()):
        m = df.topic == t
        size = 55 if t != "Unclassified" else 18
        alpha = 0.85 if t != "Unclassified" else 0.25
        ax.scatter(coords[m, 0], coords[m, 1], s=size, alpha=alpha,
                  color=topic_colors[t], label=t, edgecolors="none")
    ax.set_title(f"{model_name}, coloured by topic group")
    if row == 0:
        ax.legend(fontsize=7, loc="best", framealpha=0.9)

    ax = axes[row, 1]
    for e in ["1985-2009", "2010-2021", "2022-2026"]:
        m = df.era.astype(str) == e
        ax.scatter(coords[m, 0], coords[m, 1], s=35, alpha=0.7,
                  color=era_colors[e], label=e, edgecolors="none")
    ax.set_title(f"{model_name}, coloured by publication era")
    if row == 0:
        ax.legend(fontsize=8, loc="best", framealpha=0.9)

for ax in axes.flat:
    ax.set_xticks([]); ax.set_yticks([])

plt.tight_layout()
plt.savefig(f"{FIG}/embedding_umap.png", dpi=150)
print(f"\nfigure written to figures/embedding_umap.png")
print("tables written to results/silhouette_scores.csv and results/umap_coordinates.csv")
print("DONE")
