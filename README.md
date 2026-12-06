# On the Effectiveness of Multi-Task Learning for 5G RAN Modeling: A Comparative Study with Single-Task Approaches

This repository contains the code for our study of **Multi-Task Learning (MTL)** versus **Single-Task Learning (STL)** for modeling 5G Radio Access Networks (RANs). The study jointly models temporal KPI dynamics, inter-cell interference and the impact of control actions.

Two tasks are learned jointly:

- **Interference / degradation detection** (binary classification)
- **KPI prediction and RAN state estimation** (regression)

The study compares STL with several MTL architectures: hard parameter sharing, cross-stitch networks, PLE, attention-based MTL and Multi-gate Mixture-of-Experts (MMoE). Models are compared on classification and regression performance, model complexity and inference efficiency.

> Architecture details, hyperparameters and the full results are reported in the paper.

---

## Datasets

| Dataset | Type | Models | Availability |
|---|---|---|---|
| **FCIQ Live Testbed** | Multi-scenario KPI time series (RSRP, RSRQ, SINR) with interference labels | LSTM-based STL and MTL | Public (obtain from the original FCIQ source) |
| **Simulator** | Graph-based single-step RAN state transitions (before/after control action) | GCN-based STL and MMoE | **Confidential — not included** |

The simulator dataset is confidential, so this repository contains only its **code**. The expected input format is described below. You can run the pipeline on your own data that follows the same structure.

---

## Repository Structure

| File | Description |
|---|---|
| `fciq_mtl.py` | FCIQ dataset: data loading, LSTM-based STL/MTL models, training, evaluation, statistics and plots |
| `simulator_gcn_mmoe.py` | Simulator dataset: GCN-based STL and MMoE, label-leakage checks, simple baselines, threshold sensitivity, statistics and plots |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |

---

## Requirements

```
numpy
pandas
scipy
scikit-learn
matplotlib
seaborn
torch
torch_geometric   # simulator script only
thop              # optional, FLOPs for the FCIQ script
```

```bash
pip install -r requirements.txt
```

A CUDA GPU is recommended but not required.

---

## Evaluation Protocol

Both scripts share the same protocol:

- **Multiple random seeds**, reported as mean ± std with 95% confidence intervals, plus paired t-test and Wilcoxon test between models.
- **Regression metrics in original physical units** after inverse scaling: MAE, RMSE, normalized MAE/RMSE, R², 95th-percentile absolute error, and MAPE/SMAPE where they are mathematically valid.
- **Classification metrics**: accuracy, balanced accuracy, precision, recall, F1, macro-F1, specificity, FPR/FNR, MCC, ROC-AUC, PR-AUC and confusion matrices.
- **Dataset description**: class distribution per split and target distributions (histogram, KDE, CDF).
- **Efficiency**: number of parameters, model size, FLOPs, training time and GPU-synchronized inference time.
- Model selection (checkpoint and, for FCIQ, decision threshold) is done on the **validation set only**.

---

## 1. FCIQ Live Testbed (`fciq_mtl.py`)

### Data layout

```
FccIQ_Dataset/
├── Lvl_4_AllRRUOn_Anomaly_label.csv
├── Lvl_5_AllRRUOn_Anomaly_label.csv
└── ...
```

Each CSV needs the columns `RSRP`, `RSRQ`, `SINR` and `lab_inf` (interference label, 0/1). Each file is split chronologically into 80% train, 10% validation and 10% test. Scaling is fitted on the training part of each file only.

### Run

```bash
FCIQ_GLOB="FccIQ_Dataset/Lvl_*.csv" \
FCIQ_SEEDS=50,51,52,53,54 \
FCIQ_BASEPATH=results_fciq \
python -u fciq_mtl.py
```

Quick test (2 epochs, 1 seed):

```bash
FCIQ_GLOB="FccIQ_Dataset/Lvl_*.csv" FCIQ_EPOCHS=2 FCIQ_SEEDS=50 FCIQ_BASEPATH=test_run python -u fciq_mtl.py
```

### Options (environment variables)

| Variable | Default | Description |
|---|---|---|
| `FCIQ_GLOB` | `FccIQ_Dataset/Lvl_*.csv` | Path pattern of the CSV files |
| `FCIQ_BASEPATH` | `results_mmoe` | Output folder |
| `FCIQ_SEEDS` | `50,51,52,53,54` | Random seeds |
| `FCIQ_EPOCHS` | `300` | Training epochs |
| `FCIQ_MODELS` | `mmoe,hardsharing,stl,crossstitch,ple,attention` | Models to train |
| `FCIQ_SELECT_ON` | `macro_f1` | Checkpoint selection on validation: `macro_f1`, `cls_loss` or `total_loss` |
| `FCIQ_POS_WEIGHT` | `0` | `1` = class-weighted BCE (train class ratio) |

### Outputs

```
results_fciq/
├── stats/            per-seed results, mean ± std / CI95, paper table, paired tests
├── distributions/    class and target distributions
├── confusion_matrices/
├── loss_curves/
├── test_curves/      predictions (CSV), prediction plots, absolute-error CDF
└── model_comparison.png
```

---

## 2. Simulator Dataset (`simulator_gcn_mmoe.py`)

> The data is confidential and is not distributed. Only the code is provided.

### Expected data layout

One sub-folder per sample (one graph):

```
raw_train/
├── sample_00001/
│   ├── node_attr_before.csv    node KPIs before the control action (must include avgDlSinr)
│   ├── node_attr_after.csv     node KPIs after the control action  (must include avgDlSinr)
│   ├── edge_idx_before.csv     graph edges (source, target)
│   └── param_increment.csv     retChange, dlPowChange, pZeroChange, alphaChange
├── sample_00002/
└── ...
```

The classification label (SINR degradation) is derived from the change in `avgDlSinr`, using a percentile threshold computed on the training set. If no validation folder is given, a fixed 10% of the training samples is used for validation.

### Run

```bash
SIM_TRAIN=/path/to/raw_train \
SIM_VAL=/path/to/raw_val \
SIM_TEST=/path/to/raw_test \
SIM_BASEPATH=results_simulator \
python -u simulator_gcn_mmoe.py
```

The script is **resumable**: finished seeds and models are skipped when it is restarted. Loaded samples are cached in the output folder.

### Options (environment variables)

| Variable | Default | Description |
|---|---|---|
| `SIM_TRAIN`, `SIM_VAL`, `SIM_TEST` | — | Data folders |
| `SIM_BASEPATH` | — | Output folder |
| `SIM_SEEDS` | `0,1,2,3,4` | Random seeds |
| `SIM_EPOCHS` | `90` | Maximum epochs (early stopping, patience 30) |
| `SIM_MODES` | `full,drop_label_kpi` | Input feature sets (`drop_label_kpi` removes `avgDlSinr` from the inputs) |
| `SIM_SENS` | `75,95` | Extra label-threshold percentiles for sensitivity analysis |
| `SIM_VAL_FRAC` | `0.1` | Validation fraction if no validation folder exists |
| `SIM_SKIP_BASELINES` | `0` | `1` = skip the simple baselines |
| `SIM_BASELINE_NODES` | `300000` | Max. training nodes for the simple baselines (memory) |

### Additional analyses

- **Label-leakage check**: rule-based and simple non-graph baselines (logistic regression, depth-3 decision tree), and retraining with the label-defining KPI removed from the inputs.
- **Threshold sensitivity**: MTL retrained with different labelling percentiles.
- **Accuracy–efficiency trade-off**: MTL/STL error ratios next to parameter, training-time and inference-time ratios.

---

## Citation

If you use this code, please cite our paper:

```bibtex
@article{kaviani2026mtl5g,
  title   = {On the Effectiveness of Multi-Task Learning for 5G RAN Modeling: A Comparative Study with Single-Task Approaches},
  author  = {Kaviani, Mina and others},
  journal = {},
  year    = {2026}
}
```

## Contact

- mina.kaviani@estudante.ufscar.br
- mina.kaviani22@gmail.com
