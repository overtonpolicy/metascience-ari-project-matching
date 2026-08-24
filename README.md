# Metascience: ARI–project matching

This repository contains the pipeline used to match UK government Areas of Research Interest (ARIs) to publicly funded research projects from UKRI Gateway to Research, Horizon 2020 and Horizon Europe.

The source tables contain 4,951 ARIs and 165,212 project records. The final release contains 249,667 retained matches involving 4,634 ARIs and 35,264 projects. ARIs use `engage_db_id` as their primary identifier and are sourced from Overton Engage and the official public ARI database at <https://ari.org.uk/>.

The datasets and fine-tuned models are published separately on Zenodo: **[Zenodo record — add link on publication]**.

## Platform support

The primary and supported environment is a Linux server with an NVIDIA CUDA GPU. This is the environment in which the pipeline is developed and run.

- **Linux + NVIDIA CUDA GPU:** supported. Required for the production reranker.
- **Mac (Apple Silicon):** partial. Harvesting and analysis work, but the reranker requires CUDA and does not run on MPS.
- **Windows:** not supported or tested.

Anything other than Linux with an NVIDIA GPU will require adapting the pipeline. The production reranker pass processes about 990,000 candidate pairs and takes approximately 20 hours on an RTX 4000 with 62 GB RAM.

## Installation

The project uses Python 3.11 and [uv](https://docs.astral.sh/uv/) for dependency management. From the repository root:

```bash
uv sync --extra gpu
uv run python scripts/check_gpu_environment.py
```

The environment check verifies Python, PyTorch/CUDA, FlashAttention2 and FAISS GPU support, and exits non-zero if any check fails. Building `flash-attn` requires a compatible local CUDA toolchain.

For harvesting or analysis on a machine without CUDA, install the base environment instead:

```bash
uv sync
```

If a CPU-only analysis needs FAISS, use `uv sync --extra cpu`. Choose either the `cpu` or `gpu` extra, not both.

Create the processing environment file:

```bash
cp processing/.env.example processing/.env
```

The code reads these variables:

| Variable | Required | Purpose |
|---|---:|---|
| `OPENAI_KEY` | For LLM stages | OpenAI API key |
| `LLM_MODEL` | No | LLM evaluation model; defaults to `gpt-5-nano` |
| `REWRITE_ARI_MODEL` | No | ARI rewriting model; defaults to `gpt-5-mini` |
| `HF_HOME` | No | Hugging Face model cache |
| `HF_HUB_CACHE` | No | Hugging Face Hub cache |
| `REWRITE_ARI_CACHE` | No | ARI rewriting cache; defaults to `cached/ARI_rewriting` |
| `LLM_LABELING_CACHE` | For `training_02` | LLM training-label cache |

Do not commit `processing/.env`.

## Working directories and data layout

Relative paths are intentional and use two launch directories:

- Run harvesters from the **repository root**. They read and write `data/` at the repository root.
- Run processing scripts and start Jupyter from **`processing/`**. From there, `../data/` is the harvested/downloaded source data, while `data/`, `models/` and `cached/` are processing artefacts.

Expected layout after downloading the Zenodo inputs and models:

```text
data/
├── ARIdataset_20260512.parquet
├── ARIdataset_20260512_rewrittenFields.parquet
├── GTR_projects_after_2015-10-31.parquet
├── Horizon2020_projects.parquet
└── HorizonEurope_projects.parquet
processing/
├── data/
│   ├── training_data_final.parquet
│   ├── final_dataset.xlsx
│   ├── llm_human_validation/
│   │   ├── set_human_20260209.xlsx
│   │   ├── set_human_20260304.csv
│   │   └── evaluated/
│   │       ├── set_human_20260209_annotator_a.xlsx
│   │       ├── set_human_20260209_annotator_b.xlsx
│   │       ├── set_human_20260209_annotator_c.xlsx
│   │       ├── set_human_20260209_annotator_d.xlsx
│   │       └── set_human_20260209_annotator_e.xlsx
│   └── production_labeling/
│       └── final_dataset_clean.parquet
└── models/
    ├── gte-large-finetuned-metascience-v1/
    └── reranker-finetuned-metascience-v1/
```

### Install the Zenodo assets automatically

Download the three ZIP archives and `SHA256SUMS.txt` from the Zenodo record into one directory. From the repository root, run:

```bash
python3 scripts/install_zenodo_assets.py /path/to/zenodo-download
```

The installer verifies the published SHA-256 checksums and ZIP integrity, validates the release contents, and places every dataset and model at the paths shown above. It does not overwrite existing assets. To check a download without installing it, use:

```bash
python3 scripts/install_zenodo_assets.py /path/to/zenodo-download --verify-only
```

## Harvesting project data

Run the harvesters from the repository root:

```bash
uv run python data_harvesting/harvesters/harvest_gtr.py
uv run python data_harvesting/harvesters/harvest_horizon2020.py
uv run python data_harvesting/harvesters/harvest_horizoneurope.py
```

Outputs are written to `data/`:

| Harvester | Output |
|---|---|
| UKRI Gateway to Research | `GTR_projects_after_2015-10-31.parquet` |
| Horizon 2020 | `Horizon2020_projects.parquet` |
| Horizon Europe | `HorizonEurope_projects.parquet` |

The GtR cutoff is pinned to 31 October 2015: the output contains projects starting strictly after that date. The Horizon harvesters process the full Horizon 2020 and Horizon Europe CORDIS programme snapshots; they do not filter projects by participant country. The harvesters use persistent HTTP caches under `data/cache_*`, so interrupted harvests can be resumed.

GtR and CORDIS project records include some linked output metadata, including publication fields. These fields remain attributes of the harvested projects; matching uses `project_id`, `project_title` and `project_abstract`.

## Running the production pipeline

Change to the processing directory before running these stages:

```bash
cd processing
```

### 1. Prepare rewritten ARIs

ARI rewriting is a preprocessing step used to standardise the language and
structure of the ARIs before semantic matching. Raw ARIs vary considerably in
style, length and emphasis: some are concise research questions, while others
contain extensive legal, administrative or policy background. Rewriting
converts them into a consistent research-oriented format while retaining their
substantive details, reducing the influence of formatting and unusually
structured outliers on retrieval.

The released Zenodo assets already include the completed output of this step as
`../data/ARIdataset_20260512_rewrittenFields.parquet`. Training and inference
read that table directly.

`ari_rewriting.py` is retained for researchers who want to understand or rerun
the original OpenAI-based rewriting process. Its cache is an implementation
detail used to resume interrupted rewriting runs; it is not distributed or
consumed by the released training and inference stages.

### 2. Retrieve and rerank candidate projects

```bash
uv run python inference_01_run_pipeline.py
```

This stage:

1. encodes ARIs and projects with `gte-large-finetuned-metascience-v1`;
2. retrieves the top 500 projects per ARI with FAISS; and
3. scores candidate pairs with `reranker-finetuned-metascience-v1`.

It writes candidate and volume-analysis files to `data/production_volume_analysis/`. The reranker is CUDA-only in this pipeline.

### 3. Evaluate and clean matches

Start Jupyter from `processing/` and run the notebook in order:

```bash
uv run jupyter lab
```

Open `inference_02_llm_evaluation.ipynb`. It sends pairs with reranker score at least 0.75 to `gpt-5-nano`, labels alignment, geographical scope and contribution type, then retains matches with alignment at least 2.

The main outputs are:

- `data/production_labeling/final_dataset_unclean.parquet` — intermediate labels before final cleaning;
- `data/production_labeling/final_dataset_clean.parquet` — cleaned release table; and
- `data/final_dataset.xlsx` — ARIs, Projects and Matches worksheets.

LLM responses are cached under `data/production_labeling/cache/`, so the notebook can resume after interruption.

## Training

The numbered notebooks reproduce candidate generation, LLM labelling, human validation, model fine-tuning and threshold selection. Run Jupyter from `processing/`:

```bash
cd processing
uv run jupyter lab
```

Run `training_01` through `training_11` in numerical order, using the persisted files described in [README_training.md](README_training.md). `training_06` and `training_09` are designed for Google Colab with an A100 GPU. The final labelled training table is included in the Zenodo datasets archive.

## Published artefacts

The Zenodo record contains three archives:

- `metascience-ari-project-matching-datasets-v1.0.0.zip` — the two ARI tables, three harvested project tables, labelled training data and final match outputs;
- `gte-large-finetuned-metascience-v1.zip` — the fine-tuned embedding model; and
- `reranker-finetuned-metascience-v1.zip` — the fine-tuned reranking model.

The record also includes a detailed `README.md` and archive checksums. The three harvested project tables are included so the matching pipeline can be rerun without repeating the source harvests.

The LLM caches and other intermediate processing artefacts are not included; the pipeline regenerates them.

## Repository structure

```text
data_harvesting/harvesters/     Project data harvesters
processing/ari_rewriting.py     ARI rewriting stage
processing/training_*.ipynb     Training and evaluation stages
processing/inference_01_*.py    Retrieval and reranking
processing/inference_02_*.ipynb LLM evaluation and final cleaning
processing/src/                 Shared prompt, LLM and data utilities
processing/tests/               Pytest tests for shared utilities
scripts/check_gpu_environment.py CUDA environment check
```

## Licensing and attribution

Code in this repository is licensed under the [MIT License](LICENSE), copyright Open Policy Ltd.

Data in the Zenodo record is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source data retains its own attribution requirements:

- UKRI Gateway to Research data: Open Government Licence;
- CORDIS data: CC BY; and
- ARI records: Overton Engage and the official public ARI database at <https://ari.org.uk/>.

The two fine-tuned models derive from `thenlper/gte-large` and `Alibaba-NLP/gte-reranker-modernbert-base`; the Zenodo record identifies the base models and Apache 2.0 licence.

## Citation

Please cite the Zenodo dataset record using the citation shown on its record page. Replace this section with the final DOI citation when the record is published.
