# PrediMarche: delta-GPS prediction

Code for training the model that predicts the change in Gait Profile Score (ΔGPS) between two clinical gait analyses, as described in:

> *[Authors]. [Title]. [Journal], [Year]. DOI: [doi]*

The model reads the kinematic gait cycles (and, optionally, the clinical examination) of a first session and predicts whether the GPS will improve at a follow-up session 18 to 36 months later.

## Task

- **Pairs:** two sessions of the same patient, 18–36 months apart (`min`, `max` in the config).
- **Target:** ΔGPS = mean GPS of the follow-up session minus mean GPS of the first session, computed per side.
- **Classes:** *improvement* when ΔGPS < −1.6° (the minimal clinically important difference of the GPS), otherwise *no improvement* (`low` in the config; `num_classes: 3` adds a *stable* class between `low` and `high`).
- **Evaluation:** 5-fold cross-validation grouped by patient, so no patient appears in both training and validation folds.

## Repository layout

```text
example/
├── train_deltagps_classification.py   # entry point: cross-validated training and evaluation
├── configs/config_delta_gps.yaml      # all hyperparameters used in the paper
├── pipeline/delta_gps_pipeline.py     # data loaders, labels, losses, metrics, plots
└── models/                            # kinematic encoder, tabular encoder, FiLM, heads
dataset/SessionDataset.py              # loads sessions, filters outlier cycles, builds session pairs
utils/                                 # GPS computation, augmentation, losses, metrics, plotting
xAI/                                   # SHAP and recurrent-encoder diagnostics
GPSPrediction/models/models.py         # model wrappers used by the SHAP analysis
data/                                  # GPS reference curves; see data/README.md for the dataset
```

## Installation

Python 3.12 was used. A CUDA GPU is used when available, otherwise the CPU.

```bash
git clone https://github.com/bluffingSavant/Predimarche
cd Predimarche
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` installs the CPU build of PyTorch on most platforms. For a GPU build, install PyTorch first by following https://pytorch.org/get-started/locally/.

## Data

The clinical data cannot be shared: it contains health data of patients followed at [institution]. [Data access statement: e.g. available from the corresponding author on reasonable request and with approval of …]

`data/README.md` describes the input file the code expects, so the code can be run on another dataset in the same format.

## Usage

Run from the repository root:

```bash
python example/train_deltagps_classification.py example/configs/config_delta_gps.yaml
```

Any config entry can be overridden on the command line:

```bash
python example/train_deltagps_classification.py example/configs/config_delta_gps.yaml \
    --data_path=path/to/dataset.npz --n_epochs=40 --feature_mode=kinematics_only
```

Useful entries:

| Entry | Meaning |
|---|---|
| `data_path` | Dataset file (`.npz`, see `data/README.md`). |
| `feature_mode` | `kinematics_only`, `hybrid` (kinematics + clinical examination) or `tabular_only`. |
| `mode` | `scratch` trains end to end. `pretrain` trains the kinematic encoder alone and saves `encoder_{fold}.pth`; `finetune` then loads them from `encoder_path`. |
| `num_classes` | 2 (improvement / no improvement) or 3 (adds a stable class). |
| `seed` | Random seed. |

Results are written to `<save_path>/<ORION_TRIAL_ID or unknown_trial>/`: `train.log`, per-fold predictions and metrics (balanced accuracy, F1, AUC), ROC curves and confusion matrices. They include patient and session identifiers from the dataset, so do not publish this folder.

The script is compatible with [Orion](https://github.com/Epistimio/orion) for hyperparameter search (`orion hunt -n <name> python example/train_deltagps_classification.py example/configs/config_delta_gps.yaml --lr~...`).

## Citation

```bibtex
```

## License

