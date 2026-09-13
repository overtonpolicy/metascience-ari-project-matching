# Metascience: ARI–project matching

This repository contains the pipeline used to match UK government Areas of Research Interest (ARIs) to publicly funded research projects from UKRI Gateway to Research, Horizon 2020 and Horizon Europe.

The source tables contain 4,951 ARIs and 165,212 project records. The final ARI–project dataset contains 249,667 retained matches involving 4,634 ARIs and 35,264 projects. ARIs use `engage_db_id` as their primary identifier and are sourced from Overton Engage and the official public ARI database at <https://ari.org.uk/>.

The datasets and fine-tuned models are published separately on Zenodo: **[Zenodo record — add link on publication]**.

We also generated an additional dataset matching UK-associated publications from OpenAlex to UK government Areas of Research Interest (ARIs), following a similar methodology using proprietary models. The resulting ARI–publication match dataset is available on Zenodo alongside the ARI–project datasets. The public export contains 21 columns and omits abstracts, internal reranker scores and display colours; readers can use the DOIs and OpenAlex IDs to access the source material.

## Supported environment

This release supports one configuration: a Linux x86-64 server with a working
NVIDIA GPU and CUDA-compatible driver. The production reranker requires GPU
acceleration, and the pipeline does not provide a CPU fallback.

The code and models may be adapted for CPU execution, but that configuration
has not been implemented or tested and would be substantially slower,
particularly during reranking. Users are welcome to make such adaptations for
their own purposes, but CPU execution and other platforms are outside the
supported scope of this release. This repository is provided as a standalone
research release and is not under active maintenance.

## Installation

The project uses Python 3.11 and [uv](https://docs.astral.sh/uv/) for dependency
management. Install `uv` first if it is not already available:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

From the repository root, create the locked GPU environment and activate it:

```bash
uv sync --locked --extra gpu
source .venv/bin/activate
```

`uv sync` creates the repository's `.venv` automatically. Once it is activated,
the remaining commands in this README use the familiar `python3` and `jupyter`
commands rather than `uv run`.

Confirm that the activated interpreter and GPU dependencies work:

```bash
which python3
python3 --version
python3 scripts/check_gpu_environment.py
```

The environment check verifies Python, PyTorch/CUDA, FlashAttention2 and FAISS
GPU support, and exits non-zero if any check fails. The GPU dependencies are
pinned to CUDA 12.8 builds and require a compatible NVIDIA driver.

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

Download the three ZIP archives from the Zenodo record into a single directory.
The directory passed to the installer must contain these three files directly:

```text
zenodo-download/
├── gte-large-finetuned-metascience-v1.zip
├── reranker-finetuned-metascience-v1.zip
└── metascience-ari-project-matching-datasets-v1.0.0.zip
```

Keep the filenames unchanged and do not extract the archives manually. Pass the
directory containing all three ZIP files, rather than the path to an individual
ZIP archive. For example, from the repository root:

```bash
python3 scripts/install_zenodo_assets.py \
  ~/Downloads/metascience-ari-project-matching-zenodo-v1.0.0
```

If `SHA256SUMS.txt` is also present in the directory, the installer verifies the
published SHA-256 checksums. If it is absent, the installer prints a warning and
continues with ZIP-integrity and release-content checks. The Zenodo `README.md`
is not required by the installer. The installer places every dataset and model
at the paths shown above and does not overwrite existing assets.

To check the archives without installing them, use:

```bash
python3 scripts/install_zenodo_assets.py \
  ~/Downloads/metascience-ari-project-matching-zenodo-v1.0.0 \
  --verify-only
```

## Harvesting project data

Run the harvesters from the repository root:

```bash
python3 data_harvesting/harvesters/harvest_gtr.py
python3 data_harvesting/harvesters/harvest_horizon2020.py
python3 data_harvesting/harvesters/harvest_horizoneurope.py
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
python3 inference_01_run_pipeline.py
```

This stage:

1. encodes ARIs and projects with `gte-large-finetuned-metascience-v1`;
2. retrieves the top 500 projects per ARI with FAISS; and
3. scores candidate pairs with `reranker-finetuned-metascience-v1`.

It writes candidate and volume-analysis files to
`data/production_volume_analysis/`. This is a long-running, computationally
intensive stage, and the reranker requires the supported NVIDIA GPU/CUDA
environment.

### 3. Evaluate and clean matches

The LLM evaluation is the final production stage. It requires a valid
`OPENAI_KEY` in `processing/.env` and makes paid calls to the OpenAI API. Review
the model and concurrency settings at the beginning of the notebook before a
full run.

Start Jupyter from `processing/`:

```bash
jupyter lab
```

Open `inference_02_llm_evaluation.ipynb` and run its cells from top to bottom.
The notebook takes the top 200 reranked candidates per ARI, sends pairs with a
reranker score of at least 0.75 to `gpt-5-nano`, and labels alignment,
geographical scope and contribution type. It then retains matches with an
alignment score of at least 2 and adds the published ARI enrichment fields.

The main outputs are:

- `data/production_labeling/final_dataset_unclean.parquet` — intermediate labels before final cleaning;
- `data/production_labeling/final_dataset_clean.parquet` — cleaned release table; and
- `data/final_dataset.xlsx` — ARIs, Projects and Matches worksheets.

LLM responses are cached under `data/production_labeling/cache/`, so rerunning
the notebook reuses completed labels and can resume after an interruption.

## Training

Model training and fine-tuning are documented separately in
[README_training.md](README_training.md). They are not required to run
inference with the models released on Zenodo.

## Published artefacts

The Zenodo record contains three ARI–project archives:

- `metascience-ari-project-matching-datasets-v1.0.0.zip` — the two ARI tables, three harvested project tables, labelled training data and final match outputs;
- `gte-large-finetuned-metascience-v1.zip` — the fine-tuned embedding model; and
- `reranker-finetuned-metascience-v1.zip` — the fine-tuned reranking model.

The separate `publications_dataset_public.parquet` is for standalone analysis and is not used by any repository script. The installer handles only the ARI–project datasets and models in the three ZIP archives: it does not install, extract or verify the publication Parquet. Installation works whether or not the publication file is downloaded, including when `SHA256SUMS.txt` lists it.

`SHA256SUMS.txt` covers the release files except itself. When all listed files are downloaded, run `sha256sum -c SHA256SUMS.txt` on Linux from the download directory to verify them all. For the three ZIPs alone, use the installer’s `--verify-only` command above. A companion `publication_metadata.json`, if supplied, records the publication export’s schema, counts and structural checks.

The record also includes a detailed `README.md`. The three harvested project tables are included so the matching pipeline can be rerun without repeating the source harvests.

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
- CORDIS data: CC BY;
- Publication metadata: OpenAlex; and
- ARI records: Overton Engage and the official public ARI database at <https://ari.org.uk/>.

The two fine-tuned models derive from `thenlper/gte-large` and `Alibaba-NLP/gte-reranker-modernbert-base`; the Zenodo record identifies the base models and Apache 2.0 licence.

## Citation

Please cite the Zenodo dataset record using the citation shown on its record page. Replace this section with the final DOI citation when the record is published.
