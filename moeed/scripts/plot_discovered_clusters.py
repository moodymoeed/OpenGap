"""
Item 9 follow-up: plot the HDBSCAN-discovered clusters on the same UMAP
projection already computed, using the actual cluster labels found by
the algorithm rather than the five predefined keyword groups.

Reuses results/umap_coordinates.csv (2D layout) and
results/cluster_assignments_full.csv (cluster labels), both already
on disk. No GPU, no re-fitting UMAP.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "/cta/users/moeed.rehman/OpenGap/moeed/results"
FIG = "/cta/users/moeed.rehman/OpenGap/moeed/figures"

coord = pd.read_csv(f"{RES}/umap_coordinates.csv")
clusters = pd.read_csv(f"{RES}/cluster_assignments_full.csv")
df = coord.merge(clusters[["pmid", "cluster_specter2", "cluster_nvembed"]], on="pmid")

fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))

for ax, model, xcol, ycol, ccol in [
    (axes[0], "SPECTER2-proximity", "s2_x", "s2_y", "cluster_specter2"),
    (axes[1], "NV-Embed", "nv_x", "nv_y", "cluster_nvembed"),
]:
    labels = sorted(df[ccol].unique())
    n_real = len([l for l in labels if l != -1])
    cmap = plt.cm.tab10(np.linspace(0, 1, max(n_real, 1)))

    noise = df[df[ccol] == -1]
    ax.scatter(noise[xcol], noise[ycol], s=15, alpha=0.25,
              color="lightgray", label=f"noise (n={len(noise)})", edgecolors="none")

    color_i = 0
    for c in labels:
        if c == -1:
            continue
        sub = df[df[ccol] == c]
        ax.scatter(sub[xcol], sub[ycol], s=60, alpha=0.85,
                  color=cmap[color_i], label=f"cluster {c} (n={len(sub)})",
                  edgecolors="none")
        color_i += 1

    ax.set_title(f"{model}\nHDBSCAN-discovered clusters "
                f"({n_real} clusters, {len(noise)}/{len(df)} unclustered)")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(fontsize=7, loc="best", framealpha=0.9)

plt.tight_layout()
plt.savefig(f"{FIG}/discovered_clusters_umap.png", dpi=150)
print("figure written to figures/discovered_clusters_umap.png")
