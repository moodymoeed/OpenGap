"""
Item 9, unsupervised follow-up: let clusters emerge on their own rather
than testing five pre-chosen topic groups. Runs HDBSCAN directly in the
original embedding space (not the 2D UMAP projection), then auto-labels
each discovered cluster from its most frequent MeSH terms and title words.

"""
import re
from collections import Counter
import numpy as np
import pandas as pd
import hdbscan

EMB = "/cta/users/moeed.rehman/OpenGap/moeed/embeddings"
RES = "/cta/users/moeed.rehman/OpenGap/moeed/results"
CSV = "/cta/users/moeed.rehman/OpenGap/data/alzheimer_pubmed.csv"

pmids = np.load(f"{EMB}/pmid_order.npy")
df = pd.read_csv(CSV).set_index("pmid").loc[pmids].reset_index()

def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)

S2 = unit(np.load(f"{EMB}/specter2_papers_proximity.npy"))
NV = np.load(f"{EMB}/nvembed_papers_512.npy")

STOP = set("the a an of and or for in with to from patients disease "
           "alzheimer's alzheimer study trial clinical randomized "
           "double blind placebo controlled effects effect".split())

def top_terms(titles, mesh_series, n=6):
    words = Counter()
    for t in titles:
        for w in re.findall(r"[a-zA-Z][a-zA-Z-]{3,}", str(t).lower()):
            if w not in STOP:
                words[w] += 1
    mesh = Counter()
    for m in mesh_series:
        for term in str(m).split(";"):
            term = term.strip().lstrip("*").split("/")[0]
            if term and term.lower() not in ("humans", "male", "female"):
                mesh[term] += 1
    return (", ".join(w for w, _ in words.most_common(n)),
            ", ".join(w for w, _ in mesh.most_common(n)))

def run(name, M, metric="euclidean"):
    if metric == "cosine":
        # HDBSCAN has no native cosine metric; normalise and use euclidean,
        # which is equivalent to cosine distance for unit vectors
        M = unit(M)
    clusterer = hdbscan.HDBSCAN(min_cluster_size=5, min_samples=3,
                                metric="euclidean")
    labels = clusterer.fit_predict(M)
    df[f"cluster_{name}"] = labels

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int((labels == -1).sum())
    print(f"\n{'='*70}")
    print(f"{name}: {n_clusters} clusters found, {n_noise} papers unclustered "
          f"(noise), {len(labels) - n_noise} papers clustered")
    print(f"{'='*70}")

    rows = []
    for c in sorted(set(labels)):
        if c == -1:
            continue
        sub = df[df[f"cluster_{name}"] == c]
        title_terms, mesh_terms = top_terms(sub.title, sub.mesh_terms)
        yr_range = f"{sub.year.min()}-{sub.year.max()}"
        print(f"\ncluster {c}  (n={len(sub)}, years {yr_range})")
        print(f"  top title words: {title_terms}")
        print(f"  top MeSH terms:  {mesh_terms}")
        rows.append({"cluster": c, "n": len(sub), "years": yr_range,
                     "top_title_words": title_terms, "top_mesh_terms": mesh_terms})
    return pd.DataFrame(rows), labels

s2_clusters, s2_labels = run("specter2", S2, metric="cosine")
nv_clusters, nv_labels = run("nvembed", NV, metric="cosine")

s2_clusters.to_csv(f"{RES}/discovered_clusters_specter2.csv", index=False)
nv_clusters.to_csv(f"{RES}/discovered_clusters_nvembed.csv", index=False)

# cross-tabulate discovered clusters against the original keyword-based topic groups
print(f"\n{'='*70}")
print("CROSS-TAB: discovered clusters vs original keyword-based topic groups")
print(f"{'='*70}")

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
df["keyword_topic"] = blob.apply(assign_topic)

for name, labels in [("SPECTER2", s2_labels), ("NV-Embed", nv_labels)]:
    print(f"\n{name}:")
    ct = pd.crosstab(df["keyword_topic"], labels)
    print(ct.to_string())

df.to_csv(f"{RES}/cluster_assignments_full.csv", index=False)
print(f"\ntables written to results/discovered_clusters_*.csv, "
      f"cluster_assignments_full.csv")
print("DONE")
