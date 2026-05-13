# On the Effectiveness of Multi-Task Learning for 5G RAN Modeling: A Comparative Study with Single-Task Approaches
# Overview
This project investigates Multi-Task Learning (MTL) architectures for modeling and optimization of 5G Radio Access Networks (RANs), with a focus on jointly capturing temporal KPI dynamics, inter-cell interference, and the impact of control actions. The study explores whether MTL provides advantages over conventional Single-Task Learning (STL) across heterogeneous 5G environments and datasets.

The work considers two complementary tasks:

Interference detection (binary classification)
KPI prediction and RAN state estimation (continuous regression and forecasting)

while reducing negative transfer between tasks and maintaining low computational overhead for practical real-time deployment in wireless networks.

The project is evaluated on two complementary datasets with different temporal and structural properties:

FCIQ Live Testbed Dataset containing multi-scenario KPI time series and Layer-1 I/Q samples for tasks such as multi-step KPI forecasting and interference detection.
Simulator Dataset modeling single-step RAN state transitions and supporting inverse control and optimization analysis.

We conduct a systematic comparison between STL and several advanced MTL architectures, including:

Hard parameter sharing
Attention-based MTL models
Expert-based architectures such as Multi-gate Mixture-of-Experts (MMoE)

The evaluation analyzes trade-offs among prediction accuracy, regression error, model complexity, and inference efficiency. Experimental results across both real-world and simulated environments show that expert-based MTL approaches—particularly MMoE—consistently achieve the best balance between performance, scalability, explainability, and computational efficiency, outperforming STL baselines and generalizing effectively across heterogeneous RAN scenarios.

# Implemented Architectures
To comprehensively evaluate the effectiveness of Multi-Task Learning (MTL) for 5G RAN modeling, we implement and compare several deep learning architectures across two complementary datasets with different temporal and structural characteristics.

For the FCIQ Live Testbed Dataset, which contains temporal KPI measurements and Layer-1 I/Q samples under multiple interference scenarios, the following LSTM-based architectures are implemented:

- STL (Single-Task Learning): Independent LSTM models for each task, including RSRP, RSRQ, SINR prediction, and interference classification, without parameter sharing.
- Hard Parameter Sharing: A shared LSTM encoder followed by task-specific regression and classification heads.
- Cross-Stitch Networks: Task-specific LSTM encoders connected through learnable Cross-Stitch Units that adaptively combine task representations.
- PLE (Progressive Layered Extraction): Multi-level shared and task-specific experts with progressive gating mechanisms to reduce negative transfer.
- MMoE (Multi-gate Mixture-of-Experts): Shared expert subnetworks with task-specific gating networks that dynamically combine expert outputs for each task.
- Attention-based MTL: Shared LSTM representations enhanced with task-specific Attention mechanisms for adaptive temporal feature aggregation.

The outputs of these models include:

- regression_out → [RSRP, RSRQ, SINR]
- cls_out → interference label

For the Simulator Dataset, which models graph-based RAN state transitions and inter-cell interference interactions, graph neural network architectures are employed:

- Graph-based STL: Independent GCN models trained separately for each prediction task.
- Graph-based MMoE: Multiple shared GCN experts combined through task-specific gating networks to jointly model inverse control and RAN parameter prediction tasks.

All implemented architectures are evaluated under a unified preprocessing, training, and evaluation framework to ensure fair comparison in terms of predictive accuracy, regression performance, model complexity, and inference efficiency.
# Training & Evaluation

-  Training loop implementation
-  Validation and testing pipeline
-  Multi-task loss computation
   - [x] Classification loss
   - [x] Per-task regression losses
- Model statistics computation
  - [x] Number of parameters
  - [x] FLOPs
  - [x] Model size


We also defined the network architecture and training hyperparameters for the models based on the FCIQ Live Testbed Dataset, which are presented in the following: 
<img width="786" height="330" alt="Screenshot from 2026-03-28 14-01-07" src="https://github.com/user-attachments/assets/6a06fe9a-35e4-4a56-943c-c8df5068a3e3" />
<img width="782" height="360" alt="Screenshot from 2026-03-28 14-01-48" src="https://github.com/user-attachments/assets/a7e6eaa7-f5fb-4ef7-ac8e-21ed3805ae39" />
<img width="789" height="337" alt="Screenshot from 2026-03-28 14-02-25" src="https://github.com/user-attachments/assets/8f0edf66-86ab-45ce-a5fa-3abdf145a055" />
<img width="769" height="301" alt="Screenshot from 2026-03-28 14-03-05" src="https://github.com/user-attachments/assets/e0af3ca7-f3e4-41d2-8fd6-6fda146c065f" />
<img width="780" height="333" alt="Screenshot from 2026-03-28 14-03-42" src="https://github.com/user-attachments/assets/4d57a0f4-3148-480f-8138-636195c15516" />
<img width="777" height="340" alt="Screenshot from 2026-03-28 14-04-25" src="https://github.com/user-attachments/assets/4ee124ae-b6df-4d23-b2a5-a46a92c74948" />

And also for the models based on the Simulator Dataset are presented in the following:
<img width="512" height="348" alt="Screenshot from 2026-05-12 15-27-44" src="https://github.com/user-attachments/assets/7186c8e6-4dd5-4b93-8a25-82ace15985c0" />
<img width="494" height="329" alt="Screenshot from 2026-05-12 15-27-38" src="https://github.com/user-attachments/assets/e4670618-96c0-47be-be72-3538e61a53b2" />


# Outputs
regression_out & cls_out predictions (saved + visualized)

Comparison of models by accuracy, loss, training time, inference time, and size
# Requirements
- numpy
-  pandas
-  torch
-  scikit-learn
-  matplotlib
-  seaborn
-  thop

# Project Structure
| File / Folder           | Description                                                      |
| -----------------------          | ---------------------------------------------------------------- |
   | `models.py`             | Models architecture |
| `main_training_loop_(train_all_models).py`                  | Training, validation, evaluation functions, Main script to train all models and evaluate performance                  |
| `Load and Preprocess Data.ipynb`             | Load, clean, scale, prepare datasets, Metrics calculation, plotting, helper functions                  |
| `dataset/`              | CSV files             |
| `README.md`             | Project documentation and instructions.                                            |
# Results
<img width="496" height="187" alt="Screenshot from 2026-05-12 15-38-56" src="https://github.com/user-attachments/assets/5a5b210e-9887-47c6-a416-ea8d9f91ff23" />
<img width="507" height="198" alt="Screenshot from 2026-05-12 15-38-57" src="https://github.com/user-attachments/assets/a3491d46-c6a4-4783-98a8-b26e7a0112ab" />
<img width="524" height="89" alt="Screenshot from 2026-05-12 15-39-05" src="https://github.com/user-attachments/assets/ac15686f-e31b-4e0c-8a7c-9be6eb351492" />
<img width="508" height="122" alt="Screenshot from 2026-05-12 15-39-00" src="https://github.com/user-attachments/assets/ff846795-934a-4e37-b9df-53210aa9db16" />

# Note
The simulator dataset is confidential; therefore, only the model definitions are included in this repository.


# Contact
For questions or collaboration:

Email: mina.kaviani@estudante.ufscar.br

Alternative: mina.kaviani22@gmail.com

