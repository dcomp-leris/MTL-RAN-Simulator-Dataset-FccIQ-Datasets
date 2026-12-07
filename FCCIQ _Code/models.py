"""Uncertainty weighting and the six LSTM-based models (STL and MTL)."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fciq.config import HIDDEN_SIZE, DROPOUT, NUM_TASKS, NUM_EXPERTS


# ============================================================
# Uncertainty Weighting  (unchanged: log(1+σ²) stable version)
# ============================================================
class UncertaintyWeighting(nn.Module):
    """weighted_i = L_i / (1+σ_i²) + log(1+σ_i²),  σ_i² = softplus(log_var_i)"""
    def __init__(self, num_tasks, task_types=None):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))
        self.task_types = task_types or ['reg'] * num_tasks

    def forward(self, losses):
        total_loss = 0.0
        weights = {}
        for i, loss in enumerate(losses):
            sigma2 = F.softplus(self.log_vars[i])
            weight = 1.0 / (1.0 + sigma2)
            penalty = torch.log(1.0 + sigma2)
            total_loss += weight * loss + penalty
            weights[f'task_{i}_weight'] = weight.item()
            weights[f'task_{i}_sigma2'] = sigma2.item()
        return total_loss, weights


# ============================================================
# Model definitions  (UNCHANGED)
# ============================================================
class SharedLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=HIDDEN_SIZE, num_layers=1, dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.dropout(lstm_out[:, -1, :])


def _head(h, drop=None):
    layers = [nn.Linear(h, h // 2), nn.ReLU()]
    if drop is not None: layers.append(nn.Dropout(drop))
    return nn.Sequential(*layers, nn.Linear(h // 2, 1))


class STLModel(nn.Module):
    def __init__(self, input_size, hidden_size=HIDDEN_SIZE, dropout=DROPOUT):
        super().__init__()
        self.rsrp_lstm = SharedLSTM(input_size, hidden_size, dropout=dropout)
        self.rsrq_lstm = SharedLSTM(input_size, hidden_size, dropout=dropout)
        self.sinr_lstm = SharedLSTM(input_size, hidden_size, dropout=dropout)
        self.cls_lstm = SharedLSTM(input_size, hidden_size, dropout=dropout)
        self.rsrp_head = _head(hidden_size); self.rsrq_head = _head(hidden_size)
        self.sinr_head = _head(hidden_size); self.cls_head = _head(hidden_size)

    def forward(self, x):
        reg_out = torch.cat([self.rsrp_head(self.rsrp_lstm(x)),
                             self.rsrq_head(self.rsrq_lstm(x)),
                             self.sinr_head(self.sinr_lstm(x))], dim=1)
        return reg_out, self.cls_head(self.cls_lstm(x))


class HardSharingModel(nn.Module):
    def __init__(self, input_size, hidden_size=HIDDEN_SIZE, dropout=DROPOUT):
        super().__init__()
        self.shared = SharedLSTM(input_size, hidden_size, dropout=dropout)
        self.rsrp_tower = _head(hidden_size, dropout); self.rsrq_tower = _head(hidden_size, dropout)
        self.sinr_tower = _head(hidden_size, dropout); self.cls_tower = _head(hidden_size, dropout)

    def forward(self, x):
        h = self.shared(x)
        return (torch.cat([self.rsrp_tower(h), self.rsrq_tower(h), self.sinr_tower(h)], dim=1),
                self.cls_tower(h))


class GatingNetwork(nn.Module):
    def __init__(self, input_size, num_experts, hidden_size=32, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_experts)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return F.softmax(self.fc2(self.dropout(F.relu(self.fc1(x)))), dim=1)


class MMOEModel(nn.Module):
    def __init__(self, input_size, hidden_size=HIDDEN_SIZE, num_experts=NUM_EXPERTS,
                 num_tasks=NUM_TASKS, dropout=DROPOUT):
        super().__init__()
        self.shared_lstm = SharedLSTM(input_size, hidden_size, dropout=dropout)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Dropout(dropout))
            for _ in range(num_experts)])
        self.gates = nn.ModuleList([GatingNetwork(hidden_size, num_experts, 32, 0.1)
                                    for _ in range(num_tasks)])
        self.rsrp_tower = _head(hidden_size); self.rsrq_tower = _head(hidden_size)
        self.sinr_tower = _head(hidden_size); self.cls_tower = _head(hidden_size)

    def forward(self, x):
        sf = self.shared_lstm(x)
        eo = torch.stack([e(sf) for e in self.experts], dim=1)
        ti = [torch.sum(eo * g(sf).unsqueeze(-1), dim=1) for g in self.gates]
        reg_out = torch.cat([self.rsrp_tower(ti[0]), self.rsrq_tower(ti[1]),
                             self.sinr_tower(ti[2])], dim=1)
        return reg_out, self.cls_tower(ti[3])


class CrossStitchUnit(nn.Module):
    def __init__(self, num_tasks, l2_reg=1e-4):
        super().__init__()
        self.cross = nn.Parameter(torch.eye(num_tasks))
        self.l2_reg = l2_reg

    def forward(self, task_feats):
        combined = torch.einsum('ij,jbh->ibh', self.cross, torch.stack(task_feats, dim=0))
        return [combined[i] for i in range(combined.shape[0])]

    def regularization_loss(self):
        eye = torch.eye(self.cross.size(0), device=self.cross.device)
        return self.l2_reg * torch.sum((self.cross - eye) ** 2)


class CrossStitchModel(nn.Module):
    def __init__(self, input_size, hidden_size=HIDDEN_SIZE, dropout=DROPOUT):
        super().__init__()
        self.rsrp_lstm = SharedLSTM(input_size, hidden_size, dropout=dropout)
        self.rsrq_lstm = SharedLSTM(input_size, hidden_size, dropout=dropout)
        self.sinr_lstm = SharedLSTM(input_size, hidden_size, dropout=dropout)
        self.cls_lstm = SharedLSTM(input_size, hidden_size, dropout=dropout)
        self.cs1 = CrossStitchUnit(NUM_TASKS); self.cs2 = CrossStitchUnit(NUM_TASKS)
        self.dropout = nn.Dropout(dropout)
        self.rsrp_head = nn.Linear(hidden_size, 1); self.rsrq_head = nn.Linear(hidden_size, 1)
        self.sinr_head = nn.Linear(hidden_size, 1); self.cls_head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        tf = [self.rsrp_lstm(x), self.rsrq_lstm(x), self.sinr_lstm(x), self.cls_lstm(x)]
        o1 = [self.dropout(t) for t in self.cs1(tf)]
        o2 = self.cs2(o1)
        reg_out = torch.cat([self.rsrp_head(o2[0]), self.rsrq_head(o2[1]),
                             self.sinr_head(o2[2])], dim=1)
        return reg_out, self.cls_head(o2[3])

    def get_cross_stitch_reg(self):
        return self.cs1.regularization_loss() + self.cs2.regularization_loss()


class PLELayer(nn.Module):
    def __init__(self, input_dim, num_shared_experts, num_task_experts, num_tasks, hidden_dim):
        super().__init__()
        self.num_tasks = num_tasks
        mk = lambda: nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(DROPOUT))
        self.shared_experts = nn.ModuleList([mk() for _ in range(num_shared_experts)])
        self.task_experts = nn.ModuleList([nn.ModuleList([mk() for _ in range(num_task_experts)])
                                           for _ in range(num_tasks)])
        self.gates = nn.ModuleList([nn.Sequential(
            nn.Linear(input_dim, 32), nn.ReLU(),
            nn.Linear(32, num_shared_experts + num_task_experts), nn.Softmax(dim=1))
            for _ in range(num_tasks)])
        self.extraction_gate = nn.Sequential(
            nn.Linear(input_dim, 32), nn.ReLU(),
            nn.Linear(32, num_shared_experts + num_tasks * num_task_experts), nn.Softmax(dim=1))

    def forward(self, task_inputs):
        mean_in = torch.stack(task_inputs, dim=0).mean(dim=0)
        shared_outs = [e(mean_in) for e in self.shared_experts]
        task_outputs, all_task_outs = [], []
        for t in range(self.num_tasks):
            t_outs = [e(task_inputs[t]) for e in self.task_experts[t]]
            all_task_outs.extend(t_outs)
            stack = torch.stack(shared_outs + t_outs, dim=1)
            task_outputs.append(torch.sum(stack * self.gates[t](task_inputs[t]).unsqueeze(-1), dim=1))
        all_stack = torch.stack(shared_outs + all_task_outs, dim=1)
        shared_output = torch.sum(all_stack * self.extraction_gate(mean_in).unsqueeze(-1), dim=1)
        return task_outputs, shared_output


class PLEModel(nn.Module):
    def __init__(self, input_size, hidden_size=HIDDEN_SIZE,
                 num_shared_experts=3, num_task_experts=2, num_layers=2):
        super().__init__()
        self.shared_lstm = SharedLSTM(input_size, hidden_size, dropout=DROPOUT)
        self.num_tasks = NUM_TASKS
        self.ple_layers = nn.ModuleList([
            PLELayer(hidden_size, num_shared_experts, num_task_experts, self.num_tasks, hidden_size)
            for _ in range(num_layers)])
        self.rsrp_tower = _head(hidden_size, DROPOUT); self.rsrq_tower = _head(hidden_size, DROPOUT)
        self.sinr_tower = _head(hidden_size, DROPOUT); self.cls_tower = _head(hidden_size, DROPOUT)

    def forward(self, x):
        sf = self.shared_lstm(x)
        tf = [sf] * self.num_tasks
        for layer in self.ple_layers:
            tf, sf = layer(tf)
        reg_out = torch.cat([self.rsrp_tower(tf[0]), self.rsrq_tower(tf[1]),
                             self.sinr_tower(tf[2])], dim=1)
        return reg_out, self.cls_tower(tf[3])


class MultiTaskAttention(nn.Module):
    def __init__(self, hidden_size=HIDDEN_SIZE, num_tasks=NUM_TASKS):
        super().__init__()
        self.num_tasks = num_tasks
        self.task_queries = nn.Parameter(torch.randn(num_tasks, hidden_size))
        self.key_proj = nn.Linear(hidden_size, hidden_size)
        self.value_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, shared_seq):
        batch, _, hidden = shared_seq.shape
        keys = self.key_proj(shared_seq); values = self.value_proj(shared_seq)
        outs = []
        for t in range(self.num_tasks):
            q = self.task_queries[t].unsqueeze(0).expand(batch, -1).unsqueeze(1)
            attn = F.softmax(torch.bmm(q, keys.transpose(1, 2)) / (hidden ** 0.5), dim=-1)
            outs.append(torch.bmm(attn, values).squeeze(1))
        return outs


class AttentionMTLModel(nn.Module):
    def __init__(self, input_size, hidden_size=HIDDEN_SIZE, dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.attention = MultiTaskAttention(hidden_size, NUM_TASKS)
        self.rsrp_tower = nn.Linear(hidden_size, 1); self.rsrq_tower = nn.Linear(hidden_size, 1)
        self.sinr_tower = nn.Linear(hidden_size, 1); self.cls_tower = nn.Linear(hidden_size, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        tf = self.attention(lstm_out)
        reg_out = torch.cat([self.rsrp_tower(tf[0]), self.rsrq_tower(tf[1]),
                             self.sinr_tower(tf[2])], dim=1)
        return reg_out, self.cls_tower(tf[3])


def get_model(name, input_size, hidden_size, dropout, num_experts):
    name = name.lower()
    if name == "stl":           return STLModel(input_size, hidden_size, dropout)
    if name == "hardsharing":   return HardSharingModel(input_size, hidden_size, dropout)
    if name in ("mmoe", "mmoe_orig"):
        return MMOEModel(input_size, hidden_size, num_experts=num_experts, dropout=dropout)
    if name == "crossstitch":   return CrossStitchModel(input_size, hidden_size, dropout)
    if name == "ple":           return PLEModel(input_size, hidden_size)
    if name == "attention":     return AttentionMTLModel(input_size, hidden_size, dropout)
    raise ValueError(f"Unknown model: {name}.")
