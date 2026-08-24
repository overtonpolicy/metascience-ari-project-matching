# Training and evaluation pipeline

This document describes how the ARI–project training data and two fine-tuned matching models are reproduced. For installation, platform support, data placement and production inference, see [README.md](README.md).

Run all local notebooks from `processing/` so their relative paths resolve correctly:

```bash
cd processing
uv run --extra gpu --frozen jupyter lab
```

The numbered stages communicate through files under `processing/data/`; they do not require a previous notebook's in-memory state. Run them in numerical order and review the path/configuration cell at the start of each notebook.

## Inputs

Place these source tables under the repository-root `data/` directory:

- `ARIdataset_20260512.parquet`
- `ARIdataset_20260512_rewrittenFields.parquet`
- `GTR_projects_after_2015-10-31.parquet`
- `Horizon2020_projects.parquet`
- `HorizonEurope_projects.parquet`

Copy `processing/.env.example` to `processing/.env`. LLM stages require `OPENAI_KEY`. `REWRITE_ARI_CACHE` is used only by `ari_rewriting.py`; `training_02` uses `LLM_LABELING_CACHE` for resumable labelling.

Pseudonymised completed annotation spreadsheets for Annotators A–E are published on Zenodo. The Zenodo asset installer places them under `processing/data/llm_human_validation/evaluated/` using the filenames expected by `training_05_analyse_human_annotations.ipynb`.

## Pipeline stages

### Step 0 — ARI rewriting

ARI rewriting standardises the language and structure of the ARIs before
semantic matching. It reduces variation caused by differences in length,
formatting and emphasis, including ARIs containing extensive legal,
administrative or policy background, while retaining substantive details.

The released workflow uses the completed rewritten table installed from
Zenodo:

`../data/ARIdataset_20260512_rewrittenFields.parquet`

`ari_rewriting.py` contains the original OpenAI-based rewriting process. Its
cache supports interrupted rewriting runs but is not distributed or used by
the released training and inference stages.

### Step 1 — Candidate-pair generation

**Notebook:** `training_01_create_candidate_pairs.ipynb`

Loads the three project datasets and the published rewritten-ARI table, encodes them with the base `thenlper/gte-large` model and retrieves the 512 nearest projects per ARI with FAISS.

Output: `data/candidates_per_ari.parquet`

### Step 2 — LLM labelling

**Notebook:** `training_02_label_training_data.ipynb`

Samples pairs across retrieval-rank bands and labels them with `gpt-5-nano`. Labels cover alignment, geographical scope and contribution type. Per-ARI responses are written to `LLM_LABELING_CACHE`, allowing interrupted runs to resume.

Outputs:

- `data/labeled_training_data.parquet`
- `data/training_data_final.parquet`

### Steps 3–5 — Human validation

**Notebooks:**

- `training_03_create_human_annotation_dataset.ipynb` samples 50 shared pairs and creates the blank annotation input.
- `training_04_label_human_dataset.ipynb` applies the same LLM prompt to those pairs.
- `training_05_analyse_human_annotations.ipynb` compares GPT labels with Annotators A–E.

Step 5 calculates quadratic-weighted Cohen's kappa for ordinal alignment, Cohen's kappa for geographical scope and Jaccard similarity for multi-label contribution type. All public annotation inputs and identifiers are pseudonymised.

Expected completed human inputs:

```text
data/llm_human_validation/evaluated/
├── set_human_20260209_annotator_a.xlsx
├── set_human_20260209_annotator_b.xlsx
├── set_human_20260209_annotator_c.xlsx
├── set_human_20260209_annotator_d.xlsx
└── set_human_20260209_annotator_e.xlsx
```

The LLM comparison file expected by Step 5 is `data/llm_labeling/labeling_20260211_113358/llm_labels.csv`.

### Step 6 — Embedding fine-tuning

**Notebook:** `training_06_colab_finetune_embeddings.ipynb`  
**Environment:** Google Colab with an A100 GPU

Fine-tunes `thenlper/gte-large` with CoSENTLoss against the continuous relevance score. The 90/10 split is stratified by ARI, so an ARI cannot appear in both training and validation data.

Before running, set `PROJECT_ROOT` in the notebook to the Google Drive directory containing `data/training_data_final.parquet`.

Outputs:

- `models/gte-large-finetuned-metascience-v1/`
- `data/validation_aris.parquet`

### Step 7 — Prompt consistency

**Notebook:** `training_07_analyse_prompt_consistency.ipynb`

Labels a shared ARI–project sample repeatedly and measures stability across runs. It requires the project and ARI source tables, candidate pairs and `OPENAI_KEY`.

Output: `data/llm_consistency_check/`

### Step 8 — Embedding evaluation

**Notebook:** `training_08_analyse_embedding_evaluation.ipynb`

Compares base and fine-tuned embedding retrieval on held-out ARIs, using cached LLM judgments to calculate precision@K, NDCG@K and rank correlation.

Outputs include:

- `data/model_evaluation/baseModel_candidates.parquet`
- `data/model_evaluation/v1_candidates.parquet`
- `data/model_evaluation/llm_labels.parquet`

### Step 9 — Reranker fine-tuning

**Notebook:** `training_09_colab_finetune_reranker.ipynb`  
**Environment:** Google Colab with an A100 GPU

Fine-tunes `Alibaba-NLP/gte-reranker-modernbert-base` as a cross-encoder on the same training data and held-out ARI split. Set `PROJECT_ROOT` to the Google Drive directory containing the Step 6 inputs and outputs.

Output: `models/reranker-finetuned-metascience-v1/`

The trained reranker requires CUDA in this pipeline and does not run on Apple MPS.

### Step 10 — Reranker evaluation

**Notebook:** `training_10_analyse_reranker_evaluation.ipynb`

Compares four configurations: base or fine-tuned embeddings, with or without the fine-tuned reranker. It uses the candidates and LLM labels produced by Step 8.

Output: `data/model_evaluation/reranker_comparison/`

### Step 11 — Threshold selection

**Notebook:** `training_11_analyse_threshold.ipynb`

Sweeps reranker thresholds against LLM alignment labels. The selected production threshold is 0.75; the published dataset subsequently retains only alignment scores 2 and 3.

Output: threshold tables and plots under `data/model_evaluation/reranker_comparison/`.

## Annotation scheme

The evaluation prompt is defined once in `src/prompt.py`.

### Alignment

| Score | Label | Behavioural framing |
|---:|---|---|
| 3 | Essential | Cite as key evidence |
| 2 | Relevant | Read carefully and possibly cite findings |
| 1 | Marginal | Skim, but unlikely to use |
| 0 | Unrelated | Do not read |

The prompt evaluates the ARI title; the background is context for interpreting that title. When uncertain between two scores, it chooses the lower score.

### Geographical scope

One of `true`, `false` or `cannot tell`, indicating whether project and ARI contexts overlap geographically.

### Contribution type

Up to two of: Direct Answer, Methodology, Data, Foundation or Unrelated.

### Relevance score used for training

Alignment maps to a base score of 0.0, 0.3, 0.6 or 0.9. Geographical overlap adds 0.1, a mismatch subtracts 0.1, and `cannot tell` makes no adjustment. Alignment 0 always remains 0.0. Contribution type is retained as metadata but is not part of this scalar training score.

## Model summary

| Role | Base model | Fine-tuned output | Training |
|---|---|---|---|
| Retrieval | `thenlper/gte-large` | `gte-large-finetuned-metascience-v1` | CoSENTLoss, 5 epochs, batch 64 |
| Reranking | `Alibaba-NLP/gte-reranker-modernbert-base` | `reranker-finetuned-metascience-v1` | MSE + sigmoid, 3 epochs, batch 32 |

Both model records must identify their base model and Apache 2.0 licence.
