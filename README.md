# OpenGap

AI-driven discovery of unknown or missing biomedical knowledge.
PURE Summer 2026 · Sabancı University, Faculty of Engineering and Natural Sciences
Supervisor: Dr. Polat Goktas

## Team

| Member | Institution | Module |
|---|---|---|
| Emily Huang | McMaster University | Candidate Gap → Evidence Retrieval → Evidence Verification |
| Moeed Ur Rehman | Sabancı University | Biomedical Literature → Text Encoder → Latent Literature Space → Novelty Score |
| Thinh Ly | Michigan State University | Biomedical KG → Graph Encoder → Link Prediction → Candidate Gap |
| Yavuz Selim Baykal | Sabancı University | Past Knowledge → Temporal Model → Predicted Relations → Future Validation |

## Structure

```
data/       shared dataset used by all four modules
emily/      evidence verification
moeed/      text representation and novelty scoring
thinh/      knowledge graph and gap generation
selim/      temporal evaluation
```

Each member organises their own folder however they like. The only shared
convention is `data/`.

## Shared dataset

All four modules run on the same corpus of approximately 200 PubMed papers on
Alzheimer's disease, so that the modules can be connected later.

`data/alzheimer_pubmed.csv`

Fields: `pmid`, `title`, `abstract`, `year`

Whoever produces the file should record here the search query used, the date it
was fetched, and how the papers were selected. PubMed is a live database, so a
query alone does not identify a fixed set of papers — the fetch date and
selection rule are what make the corpus traceable.

- Query:
- Fetch date:
- Selection rule:
- Produced by:

## Running the modules

Each folder contains its own README with setup and run instructions. There is no
shared environment; the modules use different model families and different
dependencies.


## Status

Individual proof-of-concept modules, due 17 August 2026. These are small
reproducible prototypes, not publication-ready models. The four modules are not
yet connected.
