"""
The single SPECTER2 vs NV-Embed-v2 comparison table named in the deliverables.
Side-by-side top-5 per hypothesis, with cosine scores and an agreement flag.
"""
import pandas as pd

RES = "/cta/users/moeed.rehman/OpenGap/moeed/results"
mine = pd.read_csv(f"{RES}/retrieval_top5.csv")

s2 = mine[mine.config == "A_s2_readme"].set_index(["hypothesis", "rank"])
nv = mine[mine.config == "NVi_instructed"].set_index(["hypothesis", "rank"])

rows = []
for h in ["S1", "S2", "S3", "W1", "W2", "U"]:
    s2_set = set(s2.loc[h].pmid)
    nv_set = set(nv.loc[h].pmid)
    for r in range(1, 6):
        a, b = s2.loc[(h, r)], nv.loc[(h, r)]
        rows.append({
            "hypothesis": h, "rank": r,
            "specter2_pmid": a.pmid,
            "specter2_cosine": round(a.cosine, 4),
            "specter2_title": str(a.title)[:60],
            "nvembed_pmid": b.pmid,
            "nvembed_cosine": round(b.cosine, 4),
            "nvembed_title": str(b.title)[:60],
            "s2_paper_also_in_nv_top5": a.pmid in nv_set,
            "nv_paper_also_in_s2_top5": b.pmid in s2_set,
        })

out = pd.DataFrame(rows)
out.to_csv(f"{RES}/comparison_table_side_by_side.csv", index=False)

print("SPECTER2 vs NV-Embed-v2, top-5 side by side\n")
for h in ["S1", "S2", "S3", "W1", "W2", "U"]:
    sub = out[out.hypothesis == h]
    ov = sum(sub.s2_paper_also_in_nv_top5)
    print(f"--- {h}  (overlap {ov}/5) ---")
    print(sub[["rank", "specter2_pmid", "specter2_cosine",
               "nvembed_pmid", "nvembed_cosine"]].to_string(index=False))
    print()

print("NOTE: cosine scores are NOT comparable across the two columns.")
print("The two embedding spaces have different dimensionality and training")
print("objectives, so 0.6 in one does not mean what 0.6 means in the other.")
print("Compare which PMIDs appear, not the magnitudes.")
print("\nwritten to results/comparison_table_side_by_side.csv")
