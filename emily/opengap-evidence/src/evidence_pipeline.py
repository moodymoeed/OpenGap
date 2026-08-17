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
    once; after that they're stored on your computer.

REQUIREMENTS (install once with):
    pip install torch transformers pandas
"""
from analysis_tools import print, visualize_embedding_vectors, plot_similarity_boxplots
print(f"Loading Python packages ...")
import os
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
import shutil
from pathlib import Path
import argparse
import json

DEFAULT_ANALYSIS_MODE = True
DEFAULT_CSV_PATH = "data/alzheimer_pubmed.csv"
DEFAULT_CPT_MAXLENGTH = 256
DEFAULT_BERT_MAXLENGTH = 256
DEFAULT_MEDCPT_TOP_K = [5]
DEFAULT_NUM_REPEATS = 10 # set >1 to repeat each hypothesis across its "paraphrases" list
DEFAULT_EVIDENCE_SCORE_SCHEMES = ['mean', 'median', 'max', 'std']
# Combine title + abstract into one string per paper. This combined text is
# what both MedCPT and BioLinkBERT will actually read for each document.
DEFAULT_DOCUMENT_FORMAT = "%s. %s"

DEFAULT_HYPOTHESES = [
    # Relatively well-established evidence
    {"level" : "STRONG", "text" : "Does donepezil counter hippocampal volume loss to some extent in Alzheimer's disease patients?",
     "paraphrases": [
        "Does donepezil counter hippocampal volume loss to some extent in Alzheimer's disease patients?",
        "Donepezil reduces hippocampal volume loss in patients with Alzheimer's disease.",
        "Is donepezil associated with reduced hippocampal atrophy in Alzheimer's disease?",
        "Can donepezil treatment slow hippocampal shrinkage in Alzheimer's disease patients?",
        "Does treatment with donepezil limit hippocampal volume decline in Alzheimer's disease?",
     ]},
    {"level" : "STRONG", "text" : "Does the accumulation of amyloid-β peptide contribute to memory failure in Alzheimer's disease patients?",
     "paraphrases": [
        "Does the accumulation of amyloid-β peptide contribute to memory failure in Alzheimer's disease patients?",
        "Amyloid-β accumulation contributes to memory failure in Alzheimer's disease.",
        "Is amyloid-β buildup a driver of memory loss in Alzheimer's disease patients?",
        "Does amyloid-β deposition lead to memory impairment in Alzheimer's disease?",
        "Memory failure in Alzheimer's disease patients is linked to amyloid-β accumulation.",
     ]},
    # Weaker / less-established evidence
    {"level" : "WEAKER", "text" : "Do Omega-3 fatty acids slow cognitive decline in Alzheimer's disease patients?",
     "paraphrases": [
        "Do Omega-3 fatty acids slow cognitive decline in Alzheimer's disease patients?",
        "Omega-3 fatty acids slows cognitive decline in Alzheimer's disease.",
        "Does Omega-3 fatty acid supplementation benefit Alzheimer's disease patients?",
        "Can Omega-3 fatty acids help maintain cognitive function in Alzheimer's disease?",
        "Does Omega-3 fatty acid supplementation affect cognitive performance in Alzheimer's disease?",
     ]},
    {"level" : "WEAKER", "text" : "Do GLP-1 receptor agonists slow cognitive decline in Alzheimer's disease patients?",
     "paraphrases": [
        "Do GLP-1 receptor agonists slow cognitive decline in Alzheimer's disease patients?",
        "GLP-1 receptor agonists slows cognitive decline in Alzheimer's disease.",
        "Do GLP-1 receptor agonists benefit Alzheimer's disease patients?",
        "Can GLP-1 receptor agonists help maintain cognitive function in Alzheimer's disease?",
        "Does GLP-1 receptor agonist treatment affect cognitive performance in Alzheimer's disease?",
     ]},
    # Intentionally unusual / implausible
    {"level" : "UNUSUAL", "text" : "Could antiviral treatment targeting herpes simplex virus slow the progression of Alzheimer's disease patients?",
     "paraphrases": [
        "Could antiviral treatment targeting herpes simplex virus slow the progression of Alzheimer's disease patients?",
        "Antiviral therapy for herpes simplex virus slows Alzheimer's disease progression.",
        "Do herpes simplex virus antivirals benefit Alzheimer's disease patients?",
        "Can herpes simplex virus treatment affect the course of Alzheimer's disease?",
        "Does antiviral therapy for herpes simplex virus influence cognitive decline in Alzheimer's disease?",
     ]},
]


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="OpenGap pipeline"
    )

    parser.add_argument(
        "--analysis-mode",
        type=lambda x: x.lower() == "true",
        default=DEFAULT_ANALYSIS_MODE,
        help="Run in analysis mode (true/false)."
    )
    parser.add_argument(
        "--csv-path",
        default=DEFAULT_CSV_PATH,
        help="Path to the input CSV file."
    )

    parser.add_argument(
        "--cpt-maxlength",
        type=int,
        default=DEFAULT_CPT_MAXLENGTH,
        help="Maximum sequence length for MedCPT."
    )

    parser.add_argument(
        "--bert-maxlength",
        type=int,
        default=DEFAULT_BERT_MAXLENGTH,
        help="Maximum sequence length for BERT."
    )

    parser.add_argument(
        "--medcpt-top-k",
        type=int,
        nargs="+",
        default=DEFAULT_MEDCPT_TOP_K,
        help="Top-K values for MedCPT."
    )

    parser.add_argument(
        "--num-repeats",
        type=int,
        default=DEFAULT_NUM_REPEATS,
        help="Number of paraphrases to evaluate per hypothesis, to measure wording sensitivity. "
             "Requires a 'paraphrases' list in each hypothesis dict; falls back to repeating "
             "the original text (which will show zero variance, since the models are deterministic)."
    )

    parser.add_argument(
        "--evidence-score-schemes",
        nargs="+",
        default=DEFAULT_EVIDENCE_SCORE_SCHEMES,
        help="Evidence score aggregation schemes."
    )

    parser.add_argument(
    "--document-format",
    default=DEFAULT_DOCUMENT_FORMAT,
    help="Format string for documents."
    )

    parser.add_argument("--hypotheses", type=json.loads, default=DEFAULT_HYPOTHESES, help="Hypotheses as a JSON list.")

    return parser.parse_args()

args = parse_arguments()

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
    return root_folder / f"{next_number:03d}"

SCRIPT_FOLDER = os.path.dirname(os.path.abspath(__file__))
RESULTS_FOLDER = (Path(SCRIPT_FOLDER) / "../results").resolve()
TEMP_FOLDER = (Path(SCRIPT_FOLDER) / "../temp").resolve()
os.makedirs(RESULTS_FOLDER, exist_ok=True)
os.makedirs(TEMP_FOLDER, exist_ok=True)

RESULTS_SUMMARY_FILENAME = f"evidence_verification_summary.csv"
RESULTS_DETAILS_FILENAME = f"evidence_verification_detailed.csv"
RESULTS_SIMILARITIES_FILENAME = f"evidence_verification_similarities_boxplot"
RESULTS_HISTORY_FOLDER = next_subfolder_folder(root_folder = RESULTS_FOLDER)
RESULTS_LATEST_SUBFOLDER = RESULTS_FOLDER
os.makedirs(RESULTS_LATEST_SUBFOLDER, exist_ok=True)
os.makedirs(RESULTS_HISTORY_FOLDER, exist_ok=True)

# ===========================================================================
# STEP 0: Load your paper dataset
# ===========================================================================
print(f"STEP 0: Loading dataset from {args.csv_path} ...")
df = pd.read_csv(args.csv_path)
print(f"Loaded {len(df)} papers.")

documents = [
    args.document_format % (title, abstract)
    for title, abstract in zip(
        df["title"].fillna(""),
        df["abstract"].fillna("")
    )
]

def encode_documents_with_medcpt(
    texts,
    max_length,
    batch_size=16,
    embedding_stored="cpt_all_embeddings"

):
    """
    Turn a list of document strings into a matrix of embeddings
    (one row of numbers per document). Done once for
    the whole corpus.

    If embedding_stored is provided:
      - Load embeddings from storage if it exists.
      - Otherwise, compute the embeddings and save them.

    If embedding_stored is None or empty:
      - Always compute the embeddings from scratch.
    """
    embedding_stored = Path(TEMP_FOLDER) / f'{embedding_stored}_maxlen{args.bert_maxlength}.pt'
    # Load stored embeddings if requested and available
    if embedding_stored and os.path.exists(embedding_stored):
        print(f"Loading stored embeddings from: {embedding_stored}")
        all_embeddings = torch.load(
            embedding_stored,
            map_location="cpu",
        )
        print(f"Loaded stored MedCPT document embeddings with shape: {all_embeddings.shape}")
        return all_embeddings

    # Encode documents
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        inputs = medcpt_doc_tokenizer(
            batch,
            truncation=True,
            padding=True,
            max_length=max_length,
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

    # Save if a storage path was provided
    if embedding_stored:
        print(f"Saving embeddings to: {embedding_stored}")
        torch.save(all_embeddings, embedding_stored)

    return all_embeddings


def encode_query_with_medcpt(text, max_length):
    """Turn a single hypothesis string into one embedding vector."""
    inputs = medcpt_query_tokenizer(
        [text], truncation=True, padding=True, max_length=max_length, return_tensors="pt"
    )
    with torch.no_grad():
        outputs = medcpt_query_model(**inputs)
    return outputs.last_hidden_state[:, 0, :]  # shape: (1, hidden_size)

def medcpt_score(query_embedding, all_embeddedings):
    return torch.matmul(query_embedding, all_embeddedings.T).squeeze(0)

def medcpt_retrieve_topk(hypothesis, cpt_all_doc_embeddedings, top_k, max_length):
    """
    Given a hypothesis, compare it against every precomputed document
    embedding and return the indices + scores of the 5 best matches.
    """
    query_embedding = encode_query_with_medcpt(hypothesis, max_length=max_length)
    # Dot product between the query vector and every document vector = relevance score
    scores = medcpt_score(query_embedding, cpt_all_doc_embeddedings).squeeze(0)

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
cpt_all_doc_embeddedings = encode_documents_with_medcpt(documents, max_length=args.cpt_maxlength)
print(f"Done. Embedding matrix shape: {tuple(cpt_all_doc_embeddedings.shape)}")


# ===========================================================================
# STEP 2: Load BioLinkBERT for semantic similarity scoring
# ===========================================================================
print("STEP 2: Loading BioLinkBERT...")

def encode_with_biolinkbert(text, max_length):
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
    max_length,
    embedding_stored="bert_all_embeddings",
):
    """
    Turn a list of document strings into a matrix of embeddings
    (one row of numbers per document). Done once, up front, for
    the whole corpus -- this is the "encode documents offline" idea
    we discussed: it only needs to happen once, not per-search.

    If embedding_stored is provided:
      - Load embeddings from storage if it exists.
      - Otherwise, compute the embeddings and save them.

    If embedding_stored is None or empty:
      - Always compute the embeddings from scratch.
    """

    embedding_stored = Path(TEMP_FOLDER) / f'{embedding_stored}_maxlen{max_length}.pt'

    # Load stored embeddings if requested and available
    if embedding_stored and os.path.exists(embedding_stored):
        print(f"Loading stored embeddings from: {embedding_stored}")
        all_embeddings = torch.load(
            embedding_stored,
            map_location="cpu",
        )
        print(f"Loaded stored BERT document embeddings with shape: {all_embeddings.shape}")
        return all_embeddings

    # Encode documents
    all_embeddings = torch.empty(0)

    count = 0
    for text in texts:
        all_embeddings = torch.cat([all_embeddings, encode_with_biolinkbert(text, max_length=args.bert_maxlength)], dim=0)
        count = count + 1
        if count % 50 == 0:
            print(f"  encoded {count} / {len(texts)} papers")

    # Save if a storage path was provided
    if embedding_stored:
        print(f"Saving embeddings to: {embedding_stored}")
        torch.save(all_embeddings, embedding_stored)

    return all_embeddings


def cosine_similarity(vec_a, vec_b):
    """A number from -1 to 1 saying how similar two vectors point (1 = identical direction)."""
    return F.cosine_similarity(vec_a, vec_b, dim=-1)

biolinkbert_tokenizer = AutoTokenizer.from_pretrained("michiyasunaga/BioLinkBERT-base")
biolinkbert_model = AutoModel.from_pretrained("michiyasunaga/BioLinkBERT-base")
biolinkbert_model.eval()
print("Encoding all papers with BioLinkBERT (one-time cost, only take a few minutes in the first time)...")
bert_all_doc_embeddedings = encode_documents_with_biolinkbert(documents, max_length = args.bert_maxlength)
print(f"Done. Embedding matrix shape: {tuple(bert_all_doc_embeddedings.shape)}")


# ===========================================================================
# STEP 3: Full pipeline for one hypothesis: retrieve -> score -> average
# ===========================================================================
print("STEP 3: Full evidence pipeline for retrieve -> score -> average")

def evaluate_hypothesis(hypothesis, cpt_all_doc_embeddedings, bert_all_doc_embeddedings, medcpt_top_k):
    topk_indices, retrieval_scores = medcpt_retrieve_topk(hypothesis, cpt_all_doc_embeddedings, top_k = medcpt_top_k, max_length=args.cpt_maxlength)
    hypothesis_embedding = encode_with_biolinkbert(hypothesis, max_length=args.bert_maxlength)

    detailed_rows = []
    similarities = []
    for rank, idx in enumerate(topk_indices):
        paper_embedding = bert_all_doc_embeddedings[idx]
        sim = cosine_similarity(hypothesis_embedding, paper_embedding).item()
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

    scheme_scores = {}
    for scheme in args.evidence_score_schemes:
        if scheme == 'median':
            scheme_scores[scheme] = float(np.median(similarities))
        elif scheme == 'max':
            scheme_scores[scheme] = float(max(similarities))
        elif scheme == 'std':
            scheme_scores[scheme] = float(np.std(similarities))
        else:
            scheme_scores[scheme] = float(sum(similarities) / len(similarities))

    return detailed_rows, scheme_scores, topk_indices, similarities


# ===========================================================================
# STEP 4: Test on 5 hypotheses (2 strong, 2 weak, 1 intentionally unusual)
# ===========================================================================

print("STEP 4: Testing the evidence pipeline with {len(hypotheses)} hypotheses ...")

for medcpt_top_k in args.medcpt_top_k:
    print("", show_time = False)

    if medcpt_top_k > len(cpt_all_doc_embeddedings):
        medcpt_top_k = len(cpt_all_doc_embeddedings)
    
    print(f">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> top-{medcpt_top_k} Med-CPT retreived papers >>>>>>>>>>>>>>>>>>>>>>>>>>>>")

    all_detailed_rows = []
    summary_rows = []
    query_index = 0

    list_similarities = []

    for h in args.hypotheses:
        print(f"Evaluating hypothesis: [{h['level']}]{h['text']}")

        paraphrases = h.get('paraphrases', [h['text']])
        if args.num_repeats > 1:
            run_texts = [paraphrases[i % len(paraphrases)] for i in range(args.num_repeats)]
        else:
            run_texts = [h['text']]

        per_scheme_runs = {scheme: [] for scheme in args.evidence_score_schemes}
        last_detailed_rows, last_topk_indices, last_similarities = None, None, None

        for run_idx, run_text in enumerate(run_texts):
            detailed_rows, scheme_scores, topk_indices, similarities = evaluate_hypothesis(
                run_text, cpt_all_doc_embeddedings, bert_all_doc_embeddedings, medcpt_top_k=medcpt_top_k)
            for scheme, score in scheme_scores.items():
                per_scheme_runs[scheme].append(score)
            # keep the last run's details/plots as representative (matches prior single-run behavior)
            last_detailed_rows, last_topk_indices, last_similarities = detailed_rows, topk_indices, similarities

        all_detailed_rows.extend(last_detailed_rows)

        summary_row = {"hypothesis": f"[{h['level']}]{h['text']}", "num_repeats": len(run_texts)}
        evidence_score_display = ''
        for scheme, scores in per_scheme_runs.items():
            repeat_mean = float(np.mean(scores))
            repeat_std = float(np.std(scores))
            summary_row[f"{scheme}_mean_across_repeats"] = round(repeat_mean, 4)
            summary_row[f"{scheme}_std_across_repeats"] = round(repeat_std, 4)
            evidence_score_display += f"{scheme}={repeat_mean:.3f}(±{repeat_std:.3f}) "
        summary_rows.append(summary_row)
        list_similarities.append({'level': h['level'], "similarities": last_similarities})
        print(f"  Evidence Score: {evidence_score_display.strip()}")

        query_index = query_index + 1
        if args.analysis_mode:
            query_vector = encode_query_with_medcpt(h['text'], max_length=args.cpt_maxlength)
            scores = medcpt_score(query_vector, cpt_all_doc_embeddedings)
            visualize_embedding_vectors(query_vector, cpt_all_doc_embeddedings, scores, model_name = 'MedCPT',
                                        topk_indices = last_topk_indices, plot_filename_prefix=f"{RESULTS_HISTORY_FOLDER}/top{medcpt_top_k}_plot_medcpt_query{query_index}")

            query_vector = encode_with_biolinkbert(h['text'], max_length=args.bert_maxlength)
            scores = cosine_similarity(query_vector, bert_all_doc_embeddedings).squeeze(0)
            visualize_embedding_vectors(query_vector, bert_all_doc_embeddedings, scores, model_name = 'BioLinkBERT',
                                        topk_indices = last_topk_indices, plot_filename_prefix=f"{RESULTS_HISTORY_FOLDER}/top{medcpt_top_k}_plot_bert_query{query_index}")
            #visualize_embedding_vectors(encode_query_with_medcpt(h['text'], max_length=args.cpt_maxlength), cpt_all_doc_embeddedings, topk_indices=last_topk_indices, plot_filename_prefix=f"{RESULTS_HISTORY_FOLDER}/plot_medcpt_query{query_index}")
            #visualize_embedding_vectors(encode_with_biolinkbert(h['text'], max_length=args.bert_maxlength), bert_all_doc_embeddedings, topk_indices=last_topk_indices, plot_filename_prefix=f"{RESULTS_HISTORY_FOLDER}/plot_bert_query{query_index}")

    # ===========================================================================
    # STEP 5: Save results
    # ===========================================================================

    print("", show_time = False)
    print("Saving results of summary and details ...")
    topk_results_details_filename = f"top{medcpt_top_k}_{RESULTS_DETAILS_FILENAME}"
    topk_results_summary_filename = f"top{medcpt_top_k}_{RESULTS_SUMMARY_FILENAME}"
    topk_results_boxplot_filename = f"top{medcpt_top_k}_{RESULTS_SIMILARITIES_FILENAME}"

    detailed_df = pd.DataFrame(all_detailed_rows)
    detailed_df.to_csv(Path(RESULTS_HISTORY_FOLDER) / topk_results_details_filename, index=False)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(Path(RESULTS_HISTORY_FOLDER) / topk_results_summary_filename, index=False)

    plot_similarity_boxplots(list_similarities, Path(RESULTS_HISTORY_FOLDER) / topk_results_boxplot_filename)
    print(
    "=" * 60 + 
    f"\n{Path(RESULTS_HISTORY_FOLDER) / topk_results_details_filename} -> the top-{medcpt_top_k} papers + both scores, for every hypothesis" +
    f"\n{Path(RESULTS_HISTORY_FOLDER) / topk_results_summary_filename} -> one Evidence Score per hypothesis" +
    "\n" + "=" * 60 +
    f"\nSummary table for the BioLinkBERT evidence scores of top-{medcpt_top_k} Med-CPT retrivied papers:", show_time = False)

    print(summary_df.to_string(index=False), show_time=False)

shutil.copytree(RESULTS_HISTORY_FOLDER, RESULTS_LATEST_SUBFOLDER, dirs_exist_ok=True)

print("DONE!")