"""
Data loading utilities for the Metascience 2025 project.

Contains data utility functions:
    - create_ari_text: Build the text representation used for embedding
    - encode_texts: Encode texts in batches with a SentenceTransformer model
"""

import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

def create_ari_text(row):
    """
    Create the text representation of an ARI used for embedding.

    Combines rewritten title, background, research questions, tags,
    and methodologies into a single string.

    Args:
        row: A pandas Series or dict-like object with rewritten ARI fields

    Returns:
        Formatted string for embedding
    """
    research_questions = row.get('research_questions', [])
    tags = row.get('tags', [])
    methodologies = row.get('methodologies', [])

    # Handle potential None or non-list values
    if not isinstance(research_questions, list):
        research_questions = []
    if not isinstance(tags, list):
        tags = []
    if not isinstance(methodologies, list):
        methodologies = []

    return (
        f"## Title: {row.get('rewritten_title', '')}\n"
        f"## Background: {row.get('rewritten_background', '')}\n"
        f"## Research questions: {' '.join(research_questions[:3])}\n"
        f"## Tags: {', '.join(tags[:5])}\n"
        f"## Methodologies: {', '.join(methodologies[:5])}"
    )


def encode_texts(model, texts, batch_size=256, desc="Encoding"):
    """
    Encode texts in batches with normalised embeddings using a SentenceTransformer.

    Args:
        model: SentenceTransformer model instance
        texts: List of strings to encode
        batch_size: Number of texts per batch
        desc: Progress bar description

    Returns:
        2D numpy array of shape (n_texts, embedding_dim)
    """
    all_embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc=desc):
        batch = texts[i:i + batch_size]
        if hasattr(batch, 'tolist'):
            batch = batch.tolist()

        embeddings = model.encode(
            batch,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        all_embeddings.append(embeddings)

    return np.vstack(all_embeddings)

def get_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"