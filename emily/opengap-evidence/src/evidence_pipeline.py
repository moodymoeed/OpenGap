"""
evidence_pipeline.py

OpenGap Evidence Verification Proof of Concept (Emily's component)
Component: Candidate Gap -> Literature Retrieval -> Evidence Verification

What this script does, in order:
  1. Loads your alzheimer_pubmed.csv dataset.
  2. Loads MedCPT (a query encoder + a document/article encoder).
  3. Uses MedCPT to find the Top-k most relevant papers for a hypothesis.
  4. Loads BioLinkBERT.
  5. Uses BioLinkBERT to measure how semantically similar the hypothesis
     is to each of those 5 retrieved papers.
  6. Averages those top-k similarity scores into one "Evidence Score."
  7. Repeats this for all example hypotheses and saves everything to CSV files.

HOW TO RUN:
    Open a terminal in this folder and type:
        python evidence_pipeline.py

    The first time you run it, it will download the MedCPT and BioLinkBERT
    models from Hugging Face (a few hundred MB total) -- this only happens
    once; after that they're cached on your computer.

REQUIREMENTS (install once with):
    pip install torch transformers pandas
"""
from analysis_tools import print, visualize_embedding_vectors
print(f"Loading Python packages ...")
import os
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
import shutil
from pathlib import Path

# System Settings
ANALYSIS_MODE = False
CSV_PATH = "data/alzheimer_pubmed.csv"
CPT_MAXLENGTH = 256
BERT_MAXLENGTH = 256
MEDCPT_TOP_K = 5
EVIDENCE_SCORE_SCHEMES = ['mean', 'median', 'max']

# Combine title + abstract into one string per paper. This combined text is
# what both MedCPT and BioLinkBERT will actually read for each document.
DOCUMENT_FORMAT_STRING = "%s. %s"

DEFAULT_HYPOTHESES = [
    # Relatively well-established evidence
    {"level" : "STRONG", "text" : "Does donepezil improve cognitive function in patients with mild to moderate Alzheimer's disease?"},
    {"level" : "STRONG", "text" : "Does the accumulation of amyloid-β peptide contribute to memory failure in Alzheimer's disease patients?"},
    # Weaker / less-established evidence
    {"level" : "WEAKER", "text" : "Do Omega-3 fatty acids slow cognitive decline in Alzheimer's disease patients?"},
    {"level" : "WEAKER", "text" : "Do GLP-1 receptor agonists slow cognitive decline in Alzheimer's disease patients?"},
    # Intentionally unusual / implausible
    {"level" : "UNUSUAL", "text" : "Could antiviral treatment targeting herpes simplex virus slow the progression of Alzheimer's disease?"},
]



def next_subfolder_folder(root_folder = 'results'):
    root = Path(root_folder)

    # Find existing numeric subfolders
    folders = [
        int(folder.name)
        for folder in root.iterdir()
        if folder.is_dir() and folder.name.isdigit()
    ]

    # Return the next folder name
    next_number = max(folders, default=0) + 1
    return f"{next_number:03d}"


SCRIPT_FOLDER = os.path.dirname(os.path.abspath(__file__))
RESULTS_FOLDER = (Path(SCRIPT_FOLDER) / "../results").resolve()
TEMP_FOLDER = (Path(SCRIPT_FOLDER) / "../temp").resolve()
os.makedirs(RESULTS_FOLDER, exist_ok=True)
os.makedirs(TEMP_FOLDER, exist_ok=True)
 
RESULTS_SUMMARY_FILENAME = f"evidence_verification_summary__maxlen{BERT_MAXLENGTH}.csv"
RESULTS_DETAILS_FILENAME = f"evidence_verification_detailed__maxlen{BERT_MAXLENGTH}.csv"
RESULTS_HISTORY_FOLDER = next_subfolder_folder(root_folder = RESULTS_FOLDER)
RESULTS_LATEST_SUBFOLDER = Path(RESULTS_FOLDER) / 'latest'
os.makedirs(RESULTS_LATEST_SUBFOLDER, exist_ok=True)
os.makedirs(RESULTS_HISTORY_FOLDER, exist_ok=True)

# ===========================================================================
# STEP 0: Load your paper dataset
# ===========================================================================
print(f"STEP 0: Loading dataset from {CSV_PATH} ...")
df = pd.read_csv(CSV_PATH)
if MEDCPT_TOP_K > len(df):
    MEDCPT_TOP_K = len(df)
print(f"Loaded {len(df)} papers.")

documents = [
    DOCUMENT_FORMAT_STRING % (title, abstract)
    for title, abstract in zip(
        df["title"].fillna(""),
        df["abstract"].fillna("")
    )
]

def encode_documents_with_medcpt(
    texts,
    batch_size=16,
    embedding_cache="cpt_all_embeddings",
):
    """
    Turn a list of document strings into a matrix of embeddings
    (one row of numbers per document). Done once, up front, for
    the whole corpus -- this is the "encode documents offline" idea
    we discussed: it only needs to happen once, not per-search.

    If embedding_cache is provided:
      - Load embeddings from the cache if it exists.
      - Otherwise, compute the embeddings and save them.

    If embedding_cache is None or empty:
      - Always compute the embeddings from scratch.
    """
    embedding_cache = Path(TEMP_FOLDER) / f'{embedding_cache}_maxlen{CPT_MAXLENGTH}.pt'    # Load cached embeddings if requested and available
    if embedding_cache and os.path.exists(embedding_cache):
        print(f"Loading cached embeddings from: {embedding_cache}")
        all_embeddings = torch.load(
            embedding_cache,
            map_location="cpu",
        )
        print(f"Loaded cached MedCPT document embeddings with shape: {all_embeddings.shape}")
        return all_embeddings

    # Encode documents
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        inputs = medcpt_doc_tokenizer(
            batch,
            truncation=True,
            padding=True,
            max_length=CPT_MAXLENGTH,
            return_tensors="pt",
        )

        with torch.no_grad():
            outputs = medcpt_doc_model(**inputs)

        # [CLS] token embedding
        cls_embeddings = outputs.last_hidden_state[:, 0, :]
        all_embeddings.append(cls_embeddings)

        print(
            f"  encoded {min(i + batch_size, len(texts))}/{len(texts)} papers"
        )

    all_embeddings = torch.cat(all_embeddings, dim=0).cpu()

    # Save if a cache path was provided
    if embedding_cache:
        print(f"Saving embeddings to: {embedding_cache}")
        torch.save(all_embeddings, embedding_cache)

    return all_embeddings


def encode_query_with_medcpt(text):
    """Turn a single hypothesis string into one embedding vector."""
    inputs = medcpt_query_tokenizer(
        [text], truncation=True, padding=True, max_length=CPT_MAXLENGTH, return_tensors="pt"
    )
    with torch.no_grad():
        outputs = medcpt_query_model(**inputs)
    return outputs.last_hidden_state[:, 0, :]  # shape: (1, hidden_size)


def medcpt_retrieve_topk(hypothesis, cpt_all_doc_embeddedings,  top_k=MEDCPT_TOP_K):
    """
    Given a hypothesis, compare it against every precomputed document
    embedding and return the indices + scores of the 5 best matches.
    """
    query_embedding = encode_query_with_medcpt(hypothesis)
    # Dot product between the query vector and every document vector = relevance score
    scores = torch.matmul(query_embedding, cpt_all_doc_embeddedings.T).squeeze(0)

    topk = torch.topk(scores, k=top_k)
    return topk.indices.tolist(), topk.values.tolist()

# ===========================================================================
# STEP 1: Load MedCPT -- one model to encode queries, one to encode documents
# ===========================================================================
print("STEP 1: Loading MedCPT models (downloads on first run)...")

medcpt_query_tokenizer = AutoTokenizer.from_pretrained("ncbi/MedCPT-Query-Encoder")
medcpt_query_model = AutoModel.from_pretrained("ncbi/MedCPT-Query-Encoder")
medcpt_query_model.eval()  # turns off training-only behavior; we're only using it, not training it

medcpt_doc_tokenizer = AutoTokenizer.from_pretrained("ncbi/MedCPT-Article-Encoder")
medcpt_doc_model = AutoModel.from_pretrained("ncbi/MedCPT-Article-Encoder")
medcpt_doc_model.eval()

print("Encoding all papers with MedCPT (one-time cost, only take a few minutes in the first time)...")
cpt_all_doc_embeddedings = encode_documents_with_medcpt(documents)
print(f"Done. Embedding matrix shape: {tuple(cpt_all_doc_embeddedings.shape)}")


# ===========================================================================
# STEP 2: Load BioLinkBERT for semantic similarity scoring
# ===========================================================================
print("STEP 2: Loading BioLinkBERT...")

def encode_with_biolinkbert(text, max_length=BERT_MAXLENGTH):
    """
    Turn one piece of text into one embedding vector using mean pooling
    (averaging together the vectors of every token, ignoring padding).
    """
    inputs = biolinkbert_tokenizer(
        text, truncation=True, padding=True, max_length=max_length, return_tensors="pt"
    )
    with torch.no_grad():
        outputs = biolinkbert_model(**inputs)
    token_embeddings = outputs.last_hidden_state             # shape: (1, num_tokens, 768)
    attention_mask = inputs["attention_mask"].unsqueeze(-1)  # marks real tokens vs padding
    summed = (token_embeddings * attention_mask).sum(dim=1)
    counts = attention_mask.sum(dim=1)
    return summed / counts  # shape: (1, 768) -- the averaged vector

def encode_documents_with_biolinkbert(
    texts,
    embedding_cache="bert_all_embeddings",
):
    """
    Turn a list of document strings into a matrix of embeddings
    (one row of numbers per document). Done once, up front, for
    the whole corpus -- this is the "encode documents offline" idea
    we discussed: it only needs to happen once, not per-search.

    If embedding_cache is provided:
      - Load embeddings from the cache if it exists.
      - Otherwise, compute the embeddings and save them.

    If embedding_cache is None or empty:
      - Always compute the embeddings from scratch.
    """

    embedding_cache = Path(TEMP_FOLDER) / f'{embedding_cache}_maxlen{BERT_MAXLENGTH}.pt'
    
    # Load cached embeddings if requested and available
    if embedding_cache and os.path.exists(embedding_cache):
        print(f"Loading cached embeddings from: {embedding_cache}")
        all_embeddings = torch.load(
            embedding_cache,
            map_location="cpu",
        )
        print(f"Loaded cached BERT document embeddings with shape: {all_embeddings.shape}")
        return all_embeddings

    # Encode documents
    all_embeddings = torch.empty(0)

    count = 0
    for text in texts:
        all_embeddings = torch.cat([all_embeddings, encode_with_biolinkbert(text)], dim=0)
        count = count + 1
        if count % 50 == 0:
            print(f"  encoded {count} / {len(texts)} papers")

    # Save if a cache path was provided
    if embedding_cache:
        print(f"Saving embeddings to: {embedding_cache}")
        torch.save(all_embeddings, embedding_cache)

    return all_embeddings


def cosine_similarity(vec_a, vec_b):
    """A number from -1 to 1 saying how similar two vectors point (1 = identical direction)."""
    return F.cosine_similarity(vec_a, vec_b).item()

biolinkbert_tokenizer = AutoTokenizer.from_pretrained("michiyasunaga/BioLinkBERT-base")
biolinkbert_model = AutoModel.from_pretrained("michiyasunaga/BioLinkBERT-base")
biolinkbert_model.eval()
print("Encoding all papers with BioLinkBERT (one-time cost, only take a few minutes in the first time)...")
bert_all_doc_embeddedings = encode_documents_with_biolinkbert(documents)
print(f"Done. Embedding matrix shape: {tuple(bert_all_doc_embeddedings.shape)}")


# ===========================================================================
# STEP 3: Full pipeline for one hypothesis: retrieve -> score -> average
# ===========================================================================
print("STEP 3: Full evidence pipeline for retrieve -> score -> average")

def evaluate_hypothesis(hypothesis, cpt_all_doc_embeddedings, bert_all_doc_embeddedings):
    topk_indices, retrieval_scores = medcpt_retrieve_topk(hypothesis, cpt_all_doc_embeddedings)
    hypothesis_embedding = encode_with_biolinkbert(hypothesis)

    detailed_rows = []
    similarities = []
    for rank, idx in enumerate(topk_indices):
        paper_embedding = bert_all_doc_embeddedings[idx]
        sim = cosine_similarity(hypothesis_embedding, paper_embedding)
        similarities.append(sim)
        detailed_rows.append({
            "hypothesis": hypothesis,
            "rank": rank + 1,
            "doc_line_num" : idx+2,
            "medcpt_retrieval_score": round(retrieval_scores[rank], 4),
            "biolinkbert_similarity": round(sim, 4),
            "pmid": df.iloc[idx]["pmid"],
            "title": df.iloc[idx]["title"],
        })

    evidence_score = ''
    for scheme in EVIDENCE_SCORE_SCHEMES:
        if 'median' == scheme:
            score = np.median(similarities)
        elif 'max' == scheme:
            score = max(similarities)
        else:
            score = sum(similarities) / len(similarities)
        evidence_score = evidence_score + f"{scheme}={score:.3f} "

    return detailed_rows, evidence_score.strip(), topk_indices


# ===========================================================================
# STEP 4: Test on 5 hypotheses (2 strong, 2 weak, 1 intentionally unusual)
# ===========================================================================
hypotheses = DEFAULT_HYPOTHESES
print("STEP 4: Testing the evidence pipeline with {len(hypotheses)} hypotheses ...")

all_detailed_rows = []
summary_rows = []
query_index = 0

for h in hypotheses:
    print(f"Evaluating hypothesis: [{h['level']}]{h['text']}")
    detailed_rows, evidence_score, topk_indices = evaluate_hypothesis(h['text'], cpt_all_doc_embeddedings, bert_all_doc_embeddedings)
    all_detailed_rows.extend(detailed_rows)
    summary_rows.append({
        "hypothesis": f"[{h['level']}]{h['text']}",
        "evidence_score": evidence_score
    })
    print(f"  Evidence Score: {evidence_score}")

    query_index = query_index + 1
    if ANALYSIS_MODE:
        visualize_embedding_vectors(encode_query_with_medcpt(h['text']), cpt_all_doc_embeddedings, topk_indices = topk_indices, plot_filename_prefix=f"{RESULTS_HISTORY_FOLDER}/plot_medcpt_query{query_index}")
        visualize_embedding_vectors(encode_with_biolinkbert(h['text']), bert_all_doc_embeddedings, topk_indices = topk_indices, plot_filename_prefix=f"{RESULTS_HISTORY_FOLDER}/plot_bert_query{query_index}")

# ===========================================================================
# STEP 5: Save results
# ===========================================================================

print("Step 5: Saving results of summary and details ...")

detailed_df = pd.DataFrame(all_detailed_rows)
detailed_df.to_csv(Path(RESULTS_HISTORY_FOLDER) / RESULTS_DETAILS_FILENAME, index=False)

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(Path(RESULTS_HISTORY_FOLDER) / RESULTS_SUMMARY_FILENAME, index=False)

print(
"=" * 60 + 
f"\nDONE. Results saved to" +
f"\n{Path(RESULTS_HISTORY_FOLDER) / RESULTS_DETAILS_FILENAME} -> the Top-{MEDCPT_TOP_K} papers + both scores, for every hypothesis" +
f"\n{Path(RESULTS_HISTORY_FOLDER) / RESULTS_SUMMARY_FILENAME} -> one Evidence Score per hypothesis" +
"\n" + "=" * 60 +
"\nSummary table:" +
summary_df.to_string(index=False)
)

shutil.copytree(RESULTS_HISTORY_FOLDER, RESULTS_LATEST_SUBFOLDER, dirs_exist_ok=True)