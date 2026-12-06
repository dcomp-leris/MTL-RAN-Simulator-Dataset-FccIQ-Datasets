# On the Effectiveness of Multi-Task Learning for 5G RAN Modeling: A Comparative Study with Single-Task Approaches

This repository contains the code for our study of **Multi-Task Learning (MTL)** versus **Single-Task Learning (STL)** for modeling 5G Radio Access Networks (RANs). The study jointly models temporal KPI dynamics, inter-cell interference and the impact of control actions.

Two tasks are learned jointly:

- **Interference / degradation detection** (binary classification)
- **KPI prediction and RAN state estimation** (regression)

The study compares STL with several MTL architectures: hard parameter sharing, cross-stitch networks, PLE, attention-based MTL and Multi-gate Mixture-of-Experts (MMoE). Models are compared on classification and regression performance, model complexity and inference efficiency.

**Main finding.** In both scenarios, the main benefit of MTL lies in **computational efficiency rather than higher predictive accuracy**. On FCIQ, all architectures reach statistically comparable interference-detection performance, STL has the lowest regression errors, and compact MTL models (hard sharing, MMoE) need about four times fewer FLOPs. On the simulator dataset, MMoE-GCN matches STL in classification with about one fifth of the parameters and inference latency, but has substantially larger regression errors for the control parameters.

> Architecture details, hyperparameters and the full results are reported in the paper.

---

## Datasets

| Dataset | Type | Models | Availability |
|---|---|---|---|
| **FCIQ Live Testbed** | Multi-scenario KPI time series (RSRP, RSRQ, SINR) with interference labels | LSTM-based STL and MTL | Public: [FCCLab FCIQ Dataset 01](https://fcclab.github.io/dataset01.html) |
| **Simulator** | Graph-based single-step RAN state transitions (before/after control action) | GCN-based STL and MMoE | **Confidential — not included** |

The simulator dataset and its graph topology information are confidential, so this repository contains only its **code**.

---

## Repository Structure

| File | Description |
|---|---|
| `fciq_mtl.py` | FCIQ dataset: data loading, LSTM-based STL/MTL models, training, evaluation, statistics and plots |
| `simulator_gcn_mmoe.py` | Simulator dataset (code only, data confidential): GCN-based STL and MMoE, training and evaluation |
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

> **The simulator dataset (Ericsson RAN simulator) is confidential.** No data or graph topology information is distributed in this repository. Only the model and evaluation code is provided. The data description below is at the level given in the paper.

Each sample is a single-step RAN state transition (previous state → action → next state), represented as a graph whose nodes are cells and whose edges model neighboring effects. Each sample provides:

- `node_attr_before` / `node_attr_after`: cell-level KPIs before and after the control action
- `param_increment`: the control-parameter changes (regression targets: `retChange`, `dlPowChange`, `pZeroChange`, `alphaChange`)
- the graph connectivity

A node is labelled as SINR-degraded (class 1) if its average downlink SINR decreases by more than a threshold τ (85th percentile of the SINR decreases in the training set). Because the label is derived from input features, the script also includes a label-leakage analysis.

### Run (requires access to the confidential data)

```bash
SIM_TRAIN=/path/to/train \
SIM_VAL=/path/to/val \
SIM_TEST=/path/to/test \
SIM_BASEPATH=results_simulator \
python -u simulator_gcn_mmoe.py
```

The script is **resumable**: finished seeds and models are skipped on restart. Main options: `SIM_SEEDS` (default `0,1,2,3,4`), `SIM_EPOCHS` (default `90`, early stopping with patience 30), `SIM_MODES` (`full,drop_label_kpi`), `SIM_SENS` (extra threshold percentiles, default `75,95`).

> ⚠️ The script writes a cache of the loaded samples (`cache_samples.pkl`) to the output folder. This file contains the confidential data and must never be committed.

### Analyses

- GCN-based STL (five separate models) vs. MMoE-GCN (one multi-task model)
- Label-leakage check: rule-based and simple non-graph baselines, and retraining without the label-defining KPI
- Threshold sensitivity (75th–95th percentile)
- Accuracy–efficiency trade-off: error ratios next to parameter, training-time and inference-time ratios

---

## Citation

If you use this code, please cite our paper:

```bibtex
@article{kaviani2026mtl5g,
  title   = {On the Effectiveness of Multi-Task Learning for 5G RAN Modeling: A Comparative Study with Single-Task Approaches},
  author  = {Kaviani, Mina and Almeida, Jurandy and Verdi, F{\'a}bio L. and Souza, Ricardo},
  journal = {Journal on Interactive Systems},
  volume  = {17},
  number  = {1},
  year    = {2026},
  doi     = {10.5753/jis.2026.XXXX}
}
```

## Contact

- mina.kaviani@estudante.ufscar.br
- mina.kaviani22@gmail.com
