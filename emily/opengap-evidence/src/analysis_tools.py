from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import numpy as np
import os
import plotly.graph_objects as go
import torch.nn.functional as F

ORIGINAL_PRINT_FUNC = print

### This function substitutes the default print function to provide more structured output (such as adding timestamps)
def print(items, show_time = True):

    current_time = datetime.now().strftime("[%H:%M:%S] ") if show_time else ""
    if type(items) == list:
        for item in items:
            ORIGINAL_PRINT_FUNC(current_time + str(item))
    else:
        ORIGINAL_PRINT_FUNC(current_time + str(items))


def visualize_embedding_vectors(
    query_vector,
    document_vectors,
    scores,
    model_name,
    topk_indices=[0,1,2,3,4],
    use_pca=True,
    use_tSNE=False,
    plot_filename_prefix=None,
):
    """
    Visualize high-dimensional document and query embeddings.

    Parameters
    ----------
    query_vector : torch.Tensor or np.ndarray
        Shape: [embedding_dim] or [1, embedding_dim]
            
    document_vectors : torch.Tensor or np.ndarray
        Shape: [num_documents, embedding_dim]

    topk_indices : list
        top-k document embeddings' indices to highlight. The first top_k
        rows in document_vectors are assumed to be the retrieved
        top-k documents.

    use_pca : bool
        Generate PCA 2D PNG and PCA 3D interactive HTML.

    use_tSNE : bool
        Generate t-SNE 2D PNG and t-SNE 3D interactive HTML.

    plot_filename_prefix : str
        Output filename prefix.

    Output
    ------
    PCA:
        <prefix>_pca.png
        <prefix>_pca_3d.html

    t-SNE:
        <prefix>_tsne.png
        <prefix>_tsne_3d.html
    """

    # ------------------------------------------------------------
    # Convert to NumPy
    # ------------------------------------------------------------

    if isinstance(document_vectors, torch.Tensor):
        document_vectors = document_vectors.detach().cpu().numpy()

    if isinstance(query_vector, torch.Tensor):
        query_vector = query_vector.detach().cpu().numpy()

    document_vectors = np.asarray(document_vectors)
    query_vector = np.asarray(query_vector)

    # Query: [embedding_dim] -> [1, embedding_dim]
    if query_vector.ndim == 1:
        query_vector = query_vector.reshape(1, -1)

    if document_vectors.ndim != 2:
        raise ValueError(
            f"document_vectors must be 2-D, got {document_vectors.shape}"
        )

    if query_vector.shape[1] != document_vectors.shape[1]:
        raise ValueError(
            "Query and document vectors must have the same dimension: "
            f"{query_vector.shape[1]} vs {document_vectors.shape[1]}"
        )

    num_documents = document_vectors.shape[0]

    # ------------------------------------------------------------
    # Combine documents + query
    # ------------------------------------------------------------

    all_vectors = np.concatenate(
        [document_vectors, query_vector],
        axis=0,
    )

    # Create output directory
    output_dir = os.path.dirname(plot_filename_prefix)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    all_indices = list(range(num_documents))
    other_indices = [i for i in all_indices if i not in topk_indices]
        
    # ------------------------------------------------------------
    # Helper for plotting 2D
    # ------------------------------------------------------------

    def plot_2d(vectors_2d, method, filename):

        document_2d = vectors_2d[:-1]
        query_2d = vectors_2d[-1]

        plt.figure(figsize=(10, 8))

        # All documents
        if num_documents > len(topk_indices):
            plt.scatter(
                document_2d[other_indices, 0],
                document_2d[other_indices, 1],
                s=15,
                alpha=0.35,
                label="Other documents",
            )

        # Top-k documents
        if len(topk_indices) > 0:
            plt.scatter(
                document_2d[topk_indices, 0],
                document_2d[topk_indices, 1],
                s=60,
                alpha=0.9,
                label=f"Top-{len(topk_indices)} documents",
            )

        # Query
        plt.scatter(
            query_2d[0],
            query_2d[1],
            s=250,
            marker="*",
            label="Query",
            zorder=10,
        )

        # Label top-k documents
        for i in range(len(topk_indices)):
            plt.annotate(
                f"#{i + 1}",
                (
                    document_2d[topk_indices[i], 0],
                    document_2d[topk_indices[i], 1],
                ),
                xytext=(6, 6),
                textcoords="offset points",
            )

        plt.annotate(
            "Query",
            (query_2d[0], query_2d[1]),
            xytext=(8, 8),
            textcoords="offset points",
        )

        plt.xlabel(f"{method} 1")
        plt.ylabel(f"{method} 2")
        plt.title(
            f"Document and Query Embeddings for {model_name} - {method}"
        )
        plt.legend()
        plt.tight_layout()

        plt.savefig(filename, dpi=200)
        plt.close()

        print(f"Saved {method} 2D plot to: {filename}")

    # ------------------------------------------------------------
    # Helper for interactive 3D Plotly plot
    # ------------------------------------------------------------

    def plot_3d(vectors_3d, method, filename):

        document_3d = vectors_3d[:-1]
        query_3d = vectors_3d[-1]

        fig = go.Figure()

        # Other documents
        if num_documents > len(topk_indices):
            fig.add_trace(
                go.Scatter3d(
                    x=document_3d[other_indices, 0],
                    y=document_3d[other_indices, 1],
                    z=document_3d[other_indices, 2],
                    mode="markers",
                    name="Other documents",
                    marker=dict(
                        size=3,
                        opacity=0.4,
                    ),
                    text=[
                        f"Document {other_indices[i]} ({scores[other_indices[i]]:.2f})"
                        for i in range(len(other_indices))
                    ],
                    hovertemplate="%{text}<extra></extra>",
                )
            )

        # Top-k documents
        if len(topk_indices) > 0:
            fig.add_trace(
                go.Scatter3d(
                    x=document_3d[topk_indices, 0],
                    y=document_3d[topk_indices, 1],
                    z=document_3d[topk_indices, 2],
                    mode="markers+text",
                    name=f"Top-{len(topk_indices)} documents",
                    marker=dict(
                        size=7,
                        opacity=1.0,
                    ),
                    text=[
                        f"#{i + 1} ({scores[topk_indices[i]]:.2f})"
                        for i in range(len(topk_indices))
                    ],
                    textposition="top center",
                    hovertemplate=(
                        "Rank %{text}"
                        "<br>X=%{x:.3f}"
                        "<br>Y=%{y:.3f}"
                        "<br>Z=%{z:.3f}"
                        "<extra></extra>"
                    ),
                )
            )

        # Query
        fig.add_trace(
            go.Scatter3d(
                x=[query_3d[0]],
                y=[query_3d[1]],
                z=[query_3d[2]],
                mode="markers+text",
                name="Query",
                marker=dict(
                    size=12,
                    symbol="diamond",
                ),
                text=["Query"],
                textposition="top center",
                hovertemplate=(
                    "Query"
                    "<br>X=%{x:.3f}"
                    "<br>Y=%{y:.3f}"
                    "<br>Z=%{z:.3f}"
                    "<extra></extra>"
                ),
            )
        )

        fig.update_layout(
            title=f"{model_name}: document and query Embeddings by {method}. Values in parentheses indicate scores.",
            scene=dict(
                xaxis_title=f"{method} 1",
                yaxis_title=f"{method} 2",
                zaxis_title=f"{method} 3",
            ),
            width=1000,
            height=800,
        )

        fig.write_html(filename)

        print(
            f"Saved interactive {method} 3D plot to: {filename}"
        )

    # ============================================================
    # PCA
    # ============================================================

    if use_pca:

        # 2D
        pca_2d = PCA(n_components=2)

        vectors_pca_2d = pca_2d.fit_transform(
            all_vectors
        )

        plot_2d(
            vectors_pca_2d,
            "PCA",
            f"{plot_filename_prefix}_pca.png",
        )

        # 3D
        pca_3d = PCA(n_components=3)

        vectors_pca_3d = pca_3d.fit_transform(
            all_vectors
        )

        plot_3d(
            vectors_pca_3d,
            "PCA",
            f"{plot_filename_prefix}_pca_3d.html",
        )

    # ============================================================
    # t-SNE
    # ============================================================

    if use_tSNE:

        # t-SNE requires at least 2 samples and perplexity
        # must be smaller than the number of samples.
        perplexity = min(
            30,
            max(1, len(all_vectors) - 1),
        )

        # 2D
        tsne_2d = TSNE(
            n_components=2,
            perplexity=perplexity,
            random_state=42,
        )

        vectors_tsne_2d = tsne_2d.fit_transform(
            all_vectors
        )

        plot_2d(
            vectors_tsne_2d,
            "t-SNE",
            f"{plot_filename_prefix}_tsne.png",
        )

        # 3D
        tsne_3d = TSNE(
            n_components=3,
            perplexity=perplexity,
            random_state=42,
        )

        vectors_tsne_3d = tsne_3d.fit_transform(
            all_vectors
        )

        plot_3d(
            vectors_tsne_3d,
            "t-SNE",
            f"{plot_filename_prefix}_tsne_3d.html",
        )

def plot_similarity_boxplots(list_of_similarities, plot_filename_prefix=None):
    labels = []
    data = []

    # ==========================================================
    # Prepare data
    # ==========================================================
    for i, entry in enumerate(list_of_similarities):
        level = entry["level"]
        similarities = entry["similarities"]

        label = f"{level} ({i + 1})"

        labels.append(label)
        data.append(similarities)

    # ==========================================================
    # Plotly boxplot
    # ==========================================================
    fig = go.Figure()

    for i, entry in enumerate(list_of_similarities):
        level = entry["level"]
        similarities = entry["similarities"]
        label = labels[i]

        fig.add_trace(
            go.Box(
                x=[label] * len(similarities),
                y=similarities,
                name=label,
                boxpoints="outliers",
                hovertemplate=(
                    f"Level: {level}<br>"
                    f"Entry: {i + 1}<br>"
                    "Similarity: %{y}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Similarity Distribution",
        xaxis_title="Level",
        yaxis_title="Similarity",
        template="plotly_white",
        showlegend=False,
    )

    if plot_filename_prefix:
        fig.write_html(f"{plot_filename_prefix}.html")

    # ==========================================================
    # Matplotlib boxplot
    # ==========================================================
    plt.figure(figsize=(10, 6))

    plt.boxplot(
        data,
        tick_labels=labels,
        showfliers=True
    )

    plt.title("Similarity Distribution")
    plt.xlabel("Level")
    plt.ylabel("Similarity")

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.5
    )

    plt.tight_layout()

    if plot_filename_prefix:
        plt.savefig(
            f"{plot_filename_prefix}.png",
            dpi=300,
            bbox_inches="tight"
        )

    plt.close()

