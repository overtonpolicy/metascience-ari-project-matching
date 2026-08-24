"""
inference_01_run_pipeline.py

Runs the first two stages of the production matching pipeline: embedding
retrieval and cross-encoder reranking. For each ARI, the script encodes
its text with a fine-tuned embedding model, retrieves the top-K most
similar research projects via FAISS, then rescores every candidate pair
with a fine-tuned cross-encoder reranker.

Ends with a volume analysis that tabulates how many ARI–project pairs
survive at various top-K and reranker-threshold combinations, informing
the configuration used by inference_02_llm_evaluation.ipynb.

The script is designed to be extensible: adding new project datasets
(e.g. NIHR, British Academy) requires only appending their parquet paths
to PROJECT_PATHS, provided they share the same schema (project_id,
project_title, project_abstract). Similarly, swapping or updating
ARI_PATH with a different ARI dataset will match against a different
set of research interests. The rest of the pipeline adapts automatically.

Pipeline position:
    ari_rewriting.py → training_* (model training) → THIS → inference_02_llm_evaluation.ipynb

Inputs:
    - ../data/GTR_projects_after_2015-10-31.parquet        UKRI projects
    - ../data/Horizon2020_projects.parquet                 Horizon 2020 projects
    - ../data/HorizonEurope_projects.parquet               Horizon Europe projects
    - ../data/ARIdataset_20260512.parquet                  ARI metadata
    - cached/ARI_rewriting/batch_*.txt                    LLM-rewritten ARI texts
      (produced by ari_rewriting.py)
    - models/gte-large-finetuned-metascience-v1            Fine-tuned embedding model
    - models/reranker-finetuned-metascience-v1             Fine-tuned cross-encoder

Outputs:
    - data/production_volume_analysis/all_candidates_top{K}.parquet
      Every ARI–project pair from FAISS retrieval (top-K per ARI) with
      similarity scores and dataset provenance.
    - data/production_volume_analysis/all_candidates_reranked.parquet
      Same pairs with an additional reranker_score column.
    - data/production_volume_analysis/volume_matrix.csv
      Pair counts at each top-K × reranker-threshold combination.

Environment variables:
    - HF_HOME: HuggingFace cache directory (optional)
    - REWRITE_ARI_CACHE: Path to rewritten ARI cache (default: cached/ARI_rewriting)

Hardware:
    Automatically selects cuda > mps > cpu via get_device(). FP16
    inference and GPU FAISS are used when CUDA is available.
"""

import os
import json
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from datetime import datetime

import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from dotenv import load_dotenv
from src.data_utils import create_ari_text, encode_texts, get_device

load_dotenv()


# ============================================================================
# CONFIGURATION
# ============================================================================

EMBEDDING_MODEL_PATH = "models/gte-large-finetuned-metascience-v1"
RERANKER_MODEL_PATH = "models/reranker-finetuned-metascience-v1"

PROJECT_PATHS = [
    '../data/GTR_projects_after_2015-10-31.parquet',
    '../data/Horizon2020_projects.parquet',
    '../data/HorizonEurope_projects.parquet',
]

ARI_PATH = '../data/ARIdataset_20260512.parquet'
REWRITE_ARI_CACHE_DIR = Path(os.getenv("REWRITE_ARI_CACHE", "cached/ARI_rewriting"))

# Search config
TOP_K = 500  # Generous — we'll analyze subsets
BATCH_SIZE = 256
USE_GPU = True if get_device() == 'cuda' else False

# Output
OUTPUT_DIR = Path("data/production_volume_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# STEP 1: LOAD AND FILTER PROJECTS
# ============================================================================

def load_and_filter_projects():
    """Load projects from all datasets with noise filtering."""
    print("\n" + "="*70)
    print("STEP 1: LOADING AND FILTERING PROJECTS")
    print("="*70)

    dfs = []
    dataset_names = ['gtr', 'horizon2020', 'horizonEurope']

    for path, name in zip(PROJECT_PATHS, dataset_names):
        df = pd.read_parquet(path)
        df['dataset'] = name
        print(f"  {name}: {len(df):,} projects")
        dfs.append(df)

    projects_df = pd.concat(dfs, ignore_index=True)
    print(f"\n  Total raw projects: {len(projects_df):,}")

    # Create project text
    projects_df['project_text'] = (
        projects_df['project_title'].fillna('') + '\n' +
        projects_df['project_abstract'].fillna('')
    )

    # ── Filter: Text dedup ─────────────────────────────────────────
    n_before_dedup = len(projects_df)
    projects_df = projects_df.drop_duplicates(subset='project_text', keep='first')
    n_dedup = n_before_dedup - len(projects_df)
    print(f"  Removed {n_dedup:,} duplicate project texts")

    print(f"\n  ✓ Final projects: {len(projects_df):,}")

    # Dataset breakdown
    for name in dataset_names:
        n = (projects_df['dataset'] == name).sum()
        print(f"    {name}: {n:,}")

    return projects_df


# ============================================================================
# STEP 2: LOAD ALL ARIs
# ============================================================================

def load_aris():
    """Load all ARIs with rewritten text."""
    print("\n" + "="*70)
    print("STEP 2: LOADING ARIs")
    print("="*70)

    # Load ARI dataset
    ari_df = pd.read_parquet(ARI_PATH)
    ari_df['engage_db_id'] = ari_df['engage_db_id'].astype(str)

    # Prefer the published rewritten-fields table installed from Zenodo.
    rewritten_path = Path(
        "../data/ARIdataset_20260512_rewrittenFields.parquet"
    )

    if rewritten_path.is_file():
        rewritten_df = pd.read_parquet(rewritten_path)
        rewritten_df["engage_db_id"] = (
            rewritten_df["engage_db_id"].astype(str)
        )
        rewritten_df = rewritten_df.reset_index(drop=True)
        print(
            f"  ✓ Loaded rewritten ARIs from {rewritten_path}: "
            f"{len(rewritten_df):,}"
        )
    else:
        # Load rewritten ARIs
        cached_data = {}
        for cache_file in REWRITE_ARI_CACHE_DIR.glob("batch_*.txt"):
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    batch_data = json.load(f)
                    for ari in batch_data:
                        ari_id = str(ari['id'])
                        cached_data[ari_id] = ari
            except Exception as e:
                print(f"  ⚠️ Error reading {cache_file}: {e}")

        rewritten_df = pd.DataFrame.from_dict(cached_data, orient='index')
        rewritten_df = rewritten_df.rename(columns={'id': 'engage_db_id'})
        rewritten_df['engage_db_id'] = rewritten_df['engage_db_id'].astype(str)
        rewritten_df = rewritten_df.reset_index(drop=True)


    # Parquet list columns deserialize as NumPy arrays.
    for column in ["research_questions", "tags", "methodologies"]:
        rewritten_df[column] = rewritten_df[column].apply(
            lambda value: value.tolist()
            if isinstance(value, np.ndarray)
            else value
        )

    # Merge
    ari_df = ari_df.merge(rewritten_df, on='engage_db_id')
    ari_df['ari_text'] = ari_df.apply(create_ari_text, axis=1)

    print(f"  ✓ Total ARIs: {len(ari_df):,}")

    return ari_df


# ============================================================================
# STEP 3: ENCODE AND SEARCH
# ============================================================================
def embed_and_search(projects_df, ari_df):
    """Encode all texts and run FAISS search."""
    print("\n" + "="*70)
    print("STEP 3: EMBEDDING AND FAISS SEARCH")
    print("="*70)

    # Load embedding model
    print(f"\n  Loading model: {EMBEDDING_MODEL_PATH}")
    cache_dir = os.getenv("HF_HOME")

    if os.path.exists(EMBEDDING_MODEL_PATH):
        model = SentenceTransformer(EMBEDDING_MODEL_PATH, device=get_device())
    else:
        model = SentenceTransformer(EMBEDDING_MODEL_PATH, cache_folder=cache_dir,
                                     device=get_device())

    if USE_GPU:
        model = model.half()

    print(f"  ✓ Model loaded (max_seq_length={model.max_seq_length})")

    # Encode projects
    print(f"\n  Encoding {len(projects_df):,} projects...")
    project_texts = projects_df['project_text'].fillna('').astype(str).tolist()
    project_embeddings = encode_texts(model, project_texts, BATCH_SIZE, "Projects")

    # Create FAISS index
    dimension = project_embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    if USE_GPU and hasattr(faiss, 'StandardGpuResources'):
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)
    index.add(project_embeddings.astype(np.float32))
    print(f"  ✓ FAISS index: {project_embeddings.shape[0]:,} vectors (dim={dimension})")

    # Encode ARIs
    print(f"\n  Encoding {len(ari_df):,} ARIs...")
    ari_texts = ari_df['ari_text'].fillna('').astype(str).tolist()
    ari_embeddings = encode_texts(model, ari_texts, BATCH_SIZE, "ARIs")

    # Search
    print(f"\n  Searching top-{TOP_K} per ARI...")
    distances, indices = index.search(ari_embeddings.astype(np.float32), TOP_K)
    print(f"  ✓ Search complete: {distances.shape}")

    # Build candidates dataframe
    print("\n  Building candidates dataframe...")
    candidates_data = []

    for ari_idx in tqdm(range(len(ari_df)), desc="Building"):
        ari_row = ari_df.iloc[ari_idx]
        ari_id = ari_row['engage_db_id']
        ari_text = ari_row['ari_text']
        ari_title = ari_row.get('title', ari_row.get('rewritten_title', ''))

        for rank, (project_idx, sim_score) in enumerate(
            zip(indices[ari_idx], distances[ari_idx])
        ):
            project_row = projects_df.iloc[project_idx]

            candidates_data.append({
                'ari_id': str(ari_id),
                'ari_title': ari_title,
                'ari_text': ari_text,
                'project_id': str(project_row['project_id']),
                'project_title': project_row['project_title'],
                'project_abstract': project_row['project_abstract'],
                'project_text': project_row['project_text'],
                'dataset': project_row['dataset'],
                'similarity_score': float(sim_score),
                'rank': rank + 1,
            })

    candidates_df = pd.DataFrame(candidates_data)
    print(f"  ✓ Total candidates: {len(candidates_df):,}")

    # Save
    output_path = OUTPUT_DIR / f"all_candidates_top{TOP_K}.parquet"
    candidates_df.to_parquet(output_path, index=False)
    print(f"  ✓ Saved to: {output_path}")

    return candidates_df


# ============================================================================
# STEP 4: RERANK
# ============================================================================

def rerank_all(candidates_df):
    """Score all candidates with the reranker."""
    print("\n" + "="*70)
    print("STEP 4: RERANKING WITH CROSS-ENCODER")
    print("="*70)

    # Load reranker
    print(f"\n  Loading reranker: {RERANKER_MODEL_PATH}")
    reranker = CrossEncoder(RERANKER_MODEL_PATH, max_length=1024, device=get_device())
    print("  ✓ Reranker loaded")

    # Score in chunks to manage memory
    pairs = list(zip(candidates_df['ari_text'].tolist(), candidates_df['project_text'].tolist()))
    print(f"\n  Scoring {len(pairs):,} pairs...")

    scores = reranker.predict(pairs, show_progress_bar=True, batch_size=64)
    candidates_df['reranker_score'] = scores

    print(f"  ✓ Scoring complete")
    print(f"    Mean reranker score: {scores.mean():.3f}")
    print(f"    Median:              {np.median(scores):.3f}")
    print(f"    Range:               [{scores.min():.3f}, {scores.max():.3f}]")

    # Save
    output_path = OUTPUT_DIR / "all_candidates_reranked.parquet"
    candidates_df.to_parquet(output_path, index=False)
    print(f"  ✓ Saved to: {output_path}")

    return candidates_df


# ============================================================================
# STEP 5: VOLUME ANALYSIS
# ============================================================================

def analyze_volumes(candidates_df):
    """Show pair volumes at different K × threshold combinations."""
    print("\n" + "="*70)
    print("STEP 5: VOLUME ANALYSIS")
    print("="*70)

    n_aris = candidates_df['ari_id'].nunique()
    n_projects = candidates_df['project_id'].nunique()
    print(f"\n  ARIs:     {n_aris:,}")
    print(f"  Projects: {n_projects:,}")

    # ── Deduplication across ARIs ────────────────────────────────────
    k_values = [50, 75, 100]
    thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

    print(f"\n" + "-"*70)
    print("UNIQUE PAIRS AT EACH TOP-K (before reranker filtering)")
    print("-"*70)

    print(f"\n  {'top-K':>8} {'Total pairs':>14} {'Unique projects':>18}")
    print(f"  {'-'*8} {'-'*14} {'-'*18}")

    for k in k_values:
        top_k_df = candidates_df[candidates_df['rank'] <= k]
        n_pairs = len(top_k_df)
        n_uniq = top_k_df['project_id'].nunique()
        print(f"  {k:>8} {n_pairs:>14,} {n_uniq:>18,}")

    # ── Dedup: unique (ari, project) pairs ───────────────────────────
    # Some projects may appear in multiple ARIs' top-K
    print(f"\n" + "-"*70)
    print("PROJECT OVERLAP ACROSS ARIs")
    print("-"*70)

    for k in [50, 100]:
        top_k_df = candidates_df[candidates_df['rank'] <= k]
        project_ari_counts = top_k_df.groupby('project_id')['ari_id'].nunique()

        print(f"\n  top-{k}:")
        print(f"    Unique projects:              {len(project_ari_counts):,}")
        print(f"    Appearing for 1 ARI only:     {(project_ari_counts == 1).sum():,}")
        print(f"    Appearing for 2-5 ARIs:       {((project_ari_counts >= 2) & (project_ari_counts <= 5)).sum():,}")
        print(f"    Appearing for 6+ ARIs:        {(project_ari_counts >= 6).sum():,}")
        print(f"    Max ARIs for single project:  {project_ari_counts.max()}")

    # ── K × Threshold matrix (pairs remaining) ──────────────────────
    print(f"\n" + "-"*70)
    print("PAIRS REMAINING: TOP-K × RERANKER THRESHOLD")
    print("-"*70)

    # Header
    print(f"\n  {'':>12}", end='')
    for t in thresholds:
        print(f" {'t='+str(t):>10}", end='')
    print(f" {'No filter':>10}")

    print(f"  {'-'*12}", end='')
    for _ in range(len(thresholds) + 1):
        print(f" {'-'*10}", end='')
    print()

    volume_data = []

    for k in k_values:
        top_k_df = candidates_df[candidates_df['rank'] <= k]
        total_pairs = len(top_k_df)

        print(f"  {'top-'+str(k):>12}", end='')
        for t in thresholds:
            remaining = len(top_k_df[top_k_df['reranker_score'] >= t])
            print(f" {remaining:>10,}", end='')
            volume_data.append({'top_k': k, 'threshold': t, 'pairs': remaining})
        print(f" {total_pairs:>10,}")
        volume_data.append({'top_k': k, 'threshold': None, 'pairs': total_pairs})

    # ── Same matrix as LLM API calls ────────────────────────────────
    print(f"\n" + "-"*70)
    print("LLM API CALLS (batch_size=5)")
    print("-"*70)

    print(f"\n  {'':>12}", end='')
    for t in thresholds:
        print(f" {'t='+str(t):>10}", end='')
    print(f" {'No filter':>10}")

    print(f"  {'-'*12}", end='')
    for _ in range(len(thresholds) + 1):
        print(f" {'-'*10}", end='')
    print()

    for k in k_values:
        top_k_df = candidates_df[candidates_df['rank'] <= k]
        total_pairs = len(top_k_df)

        print(f"  {'top-'+str(k):>12}", end='')
        for t in thresholds:
            remaining = len(top_k_df[top_k_df['reranker_score'] >= t])
            api_calls = remaining // 5
            print(f" {api_calls:>10,}", end='')
        print(f" {total_pairs // 5:>10,}")

    # ── Per-ARI stats at selected configurations ─────────────────────
    print(f"\n" + "-"*70)
    print("PER-ARI STATS: average candidates kept per ARI")
    print("-"*70)

    print(f"\n  {'':>12}", end='')
    for t in thresholds:
        print(f" {'t='+str(t):>10}", end='')
    print(f" {'No filter':>10}")

    print(f"  {'-'*12}", end='')
    for _ in range(len(thresholds) + 1):
        print(f" {'-'*10}", end='')
    print()

    for k in k_values:
        top_k_df = candidates_df[candidates_df['rank'] <= k]

        print(f"  {'top-'+str(k):>12}", end='')
        for t in thresholds:
            kept_per_ari = top_k_df[top_k_df['reranker_score'] >= t].groupby('ari_id').size()
            avg_kept = kept_per_ari.mean() if len(kept_per_ari) > 0 else 0
            print(f" {avg_kept:>10.1f}", end='')
        print(f" {k:>10.1f}")

    # ── ARIs with very few candidates ────────────────────────────────
    print(f"\n" + "-"*70)
    print("ARIs WITH < 10 CANDIDATES AFTER FILTERING")
    print("-"*70)

    print(f"\n  {'':>12}", end='')
    for t in thresholds:
        print(f" {'t='+str(t):>10}", end='')
    print()

    print(f"  {'-'*12}", end='')
    for _ in range(len(thresholds)):
        print(f" {'-'*10}", end='')
    print()

    for k in [75, 100, 150]:
        top_k_df = candidates_df[candidates_df['rank'] <= k]

        print(f"  {'top-'+str(k):>12}", end='')
        for t in thresholds:
            kept_per_ari = top_k_df[top_k_df['reranker_score'] >= t].groupby('ari_id').size()
            # Count ARIs with < 10 candidates
            n_starved = (kept_per_ari < 10).sum()
            # Also count ARIs with 0 candidates (not in kept_per_ari at all)
            n_zero = n_aris - len(kept_per_ari)
            total_starved = n_starved + n_zero
            print(f" {total_starved:>10,}", end='')
        print()

    # Save volume data
    pd.DataFrame(volume_data).to_csv(OUTPUT_DIR / 'volume_matrix.csv', index=False)
    print(f"\n  ✓ Volume data saved to: {OUTPUT_DIR / 'volume_matrix.csv'}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("="*70)
    print("PRODUCTION VOLUME ANALYSIS")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)

    # Step 1: Load projects
    projects_df = load_and_filter_projects()

    # Step 2: Load ARIs
    ari_df = load_aris()

    # Step 3: Embed and search
    candidates_df = embed_and_search(projects_df, ari_df)

    # Step 4: Rerank
    candidates_df = rerank_all(candidates_df)

    # Step 5: Analyze volumes
    analyze_volumes(candidates_df)

    print("\n" + "="*70)
    print(f"COMPLETE: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Outputs saved to: {OUTPUT_DIR}")
    print("="*70)


if __name__ == "__main__":
    main()
