# Graph of Functional Connectomes with ROI-Aligned Message Passing for Multimodal Brain Disorder Diagnosis

Reference implementation and cohort adapters for **Graph of Functional Connectomes with ROI-Aligned Message Passing for Multimodal Brain Disorder Diagnosis**.

The repository contains the main model modules, training-split phenotype and FC-feature preprocessing, a ten-fold training/evaluation entry point, four cohort configuration files, and a synthetic smoke test. Prepare cohort FC matrices and metadata locally in the format below, then pass their directory to the command line.

## Repository layout

```text
neural_networks_code_release/
├── configs/                  # ADHD, Cannabis, BSNIP, and ABIDE adapters
├── src/brain_graph/          # model, data, preprocessing, training, metrics
├── tests/                    # synthetic shape/gradient/smoke checks
├── requirements.txt
└── README.md
```

## Environment

Python 3.10 or 3.11 is recommended. Install a PyTorch build compatible with the local CPU or CUDA environment first, then install the remaining packages.

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux/macOS
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

For GPU execution, install the matching PyTorch/CUDA wheel from the official PyTorch instructions before installing `torch-geometric`. CPU execution is supported for smoke tests and small data.

## Local data format

Each cohort directory must contain:

```text
<data-dir>/
├── fc.npy           # float array [participants, ROIs, ROIs]
└── metadata.csv     # one row per participant, in the same order as fc.npy
```

`metadata.csv` must contain `label` encoded as 0/1. The adapter verifies row counts, finite FC values, square symmetric matrices, and the configured ROI count. Optional `participant_id` values are used only for alignment checks and are not required by the model. Categorical and continuous phenotype columns are specified in each YAML file. Missing categorical values are mapped to an explicit missing category. Continuous values are imputed and min-max scaled using the inner training split only.

The data arrays are loaded from the user-provided directory. The repository never downloads cohort data. Do not commit `fc.npy`, `metadata.csv`, participant IDs, or derived caches to a public repository.

## Cohort adapters

The adapters encode the phenotype inputs described in the manuscript:

| Config | FC representation expected by the adapter | Phenotype fields | ROI count |
|---|---|---|---:|
| `configs/adhd.yaml` | Fisher-transformed AAL116 FC | site, sex, age | 116 |
| `configs/cannabis.yaml` | Stanford90 FC | sex, age | 90 |
| `configs/bsnip.yaml` | modified Brainnetome FC | source cohort, sex, age | 250 |
| `configs/abide.yaml` | signed PyKale AAL116 Pearson FC | site, sex, age | 116 |

The CSV column names in each config are the expected column names. Rename local metadata columns or edit the categorical and continuous column lists in the YAML file before running. The Cannabis adapter uses sex and age. Prepare each cohort's FC matrices and atlas representation before running its adapter.

## Training

Run a ten-fold stratified evaluation for a cohort with its YAML adapter:

```bash
python -m brain_graph.train \
  --config configs/adhd.yaml \
  --data-dir /path/to/local/adhd \
  --output-dir runs/adhd
```

Replace the config and data directory for Cannabis, BSNIP, or ABIDE. On Windows PowerShell, use backticks for multiline commands or enter the command on one line.

No random seed is fixed in the source or command examples. When `--seed` is omitted, a seed is drawn at runtime and written to the run metadata. To reproduce a particular run, pass an integer explicitly with `--seed <integer>`. The same seed controls fold assignment and stochastic model initialization.

By default, each outer fold reserves a stratified validation subset from the remaining participants. Feature scaling, recursive feature elimination, phenotype preprocessing, and VAE pretraining are fitted on the inner training subset. Candidate profiles are selected by validation cross-entropy. Test labels are used only for final fold metrics. The subject graph is transductive and may use unlabeled features from all participants, as described in the manuscript.

Useful options:

```text
--folds 10                 Number of outer folds
--seed INTEGER             Optional run seed; omitted means runtime-generated
--device auto|cpu|cuda     Compute device
--max-epochs INTEGER       Optional epoch cap override
--patience INTEGER         Optional early-stopping override
--smoke                    Run a reduced synthetic-data check instead of cohort training
```

The run directory includes fold assignments, selected candidate/profile, validation history, test-fold metrics, and the effective seed. Checkpoints and caches remain under the chosen output directory.

## Smoke test

```bash
python -m unittest discover -s tests -v
python -m brain_graph.train --smoke --output-dir runs/smoke
```

The smoke test creates temporary synthetic arrays and does not access or write cohort data.

## Implementation notes

The model path comprises VAE phenotype encoding and participant affinity construction, PBA conditioning, corresponding-ROI exchange, recipient-specific FC integration, shared ROI-weighted readout, regional residual injection into CCR-GE, phenotype graph encoding, sample-adaptive fusion, and supervised cross-entropy. Regional mixing in this package combines initial and propagated ROI features with a learned two-logit softmax. The adapters provide training-split phenotype processing and FC feature selection for the four configured cohorts.

