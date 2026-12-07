"""Uncertainty weighting, GCN experts, MTL MMoE-GCN and STL GCN models."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from simulator.config import NUM_CLS


# ============================================================
# UNCERTAINTY WEIGHTING  (unchanged)
# ============================================================
class UncertaintyWeighting(nn.Module):
    def __init__(self, num_tasks: int):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))

    def forward(self, losses: list):
        total = torch.zeros(1, device=self.log_vars.device)
        info = {}
        for i, loss in enumerate(losses):
            sigma2 = F.softplus(self.log_vars[i])
            weight = 1.0 / (1.0 + sigma2)
            total = total + weight * loss + torch.log(1.0 + sigma2)
            info[f'task_{i}_weight'] = weight.item(); info[f'task_{i}_sigma2'] = sigma2.item()
        return total.squeeze(), info


# ============================================================
# MODELS  (unchanged)
# ============================================================
class GCNExpert(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.gcn1 = GCNConv(input_dim, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)

    def forward(self, x, edge_index):
        edge_index = edge_index.long()          # stored as int32 to save RAM
        return F.relu(self.gcn2(F.relu(self.gcn1(x, edge_index)), edge_index))


class MTL_MMoE_GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_experts=4, num_reg_tasks=4, dropout_p=0.3):
        super().__init__()
        self.experts = nn.ModuleList([GCNExpert(input_dim, hidden_dim) for _ in range(num_experts)])
        self.gate_cls = nn.Linear(input_dim, num_experts)
        self.gate_reg = nn.Linear(input_dim, num_experts)
        self.dropout = nn.Dropout(dropout_p)
        self.cls_head = nn.Linear(hidden_dim, NUM_CLS)
        self.reg_head = nn.Linear(hidden_dim, num_reg_tasks)

    def forward(self, x, edge_index):
        stack = torch.stack([e(x, edge_index) for e in self.experts], dim=2)
        w_cls = F.softmax(self.gate_cls(x), dim=1); w_reg = F.softmax(self.gate_reg(x), dim=1)
        out_cls = self.dropout(torch.einsum('nhk,nk->nh', stack, w_cls))
        out_reg = self.dropout(torch.einsum('nhk,nk->nh', stack, w_reg))
        return self.cls_head(out_cls), self.reg_head(out_reg)


class STL_MMoE_GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_experts=4, dropout_p=0.3, task_type='cls'):
        super().__init__()
        self.experts = nn.ModuleList([GCNExpert(input_dim, hidden_dim) for _ in range(num_experts)])
        self.gate = nn.Linear(input_dim, num_experts)
        self.dropout = nn.Dropout(dropout_p)
        self.head = nn.Linear(hidden_dim, NUM_CLS if task_type == 'cls' else 1)

    def forward(self, x, edge_index):
        stack = torch.stack([e(x, edge_index) for e in self.experts], dim=2)
        w = F.softmax(self.gate(x), dim=1)
        return self.head(self.dropout(torch.einsum('nhk,nk->nh', stack, w)))


def get_model_metrics(model, input_dim, hidden_dim, num_experts, avg_nodes=50):
    tp = sum(p.numel() for p in model.parameters())
    mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    ae = 3 * avg_nodes
    tf = (num_experts * (2 * ae * input_dim * hidden_dim + 2 * ae * hidden_dim * hidden_dim)
          + 2 * avg_nodes * input_dim * num_experts + 2 * avg_nodes * hidden_dim * 5)
    hr = lambda n: f"{n/1e9:.2f}G" if n >= 1e9 else f"{n/1e6:.2f}M" if n >= 1e6 else f"{n/1e3:.2f}K"
    return {'total_params': tp, 'model_size_mb': mb, 'flops': tf, 'flops_readable': hr(tf)}
