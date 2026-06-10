# ============================================================
# GCN EXPERT
# ============================================================
class GCNExpert(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.gcn1 = GCNConv(input_dim, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)

    def forward(self, x, edge_index):
        x = F.relu(self.gcn1(x, edge_index))
        x = F.relu(self.gcn2(x, edge_index))
        return x


# ============================================================
# MTL MODEL — 
# ============================================================
class MTL_MMoE_GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_experts=4,
                 num_reg_tasks=4, dropout_p=0.3):
        super().__init__()
        self.experts  = nn.ModuleList(
            [GCNExpert(input_dim, hidden_dim) for _ in range(num_experts)]
        )
        self.gate_cls = nn.Linear(input_dim, num_experts)
        self.gate_reg = nn.Linear(input_dim, num_experts)
        self.dropout  = nn.Dropout(dropout_p)
        self.cls_head = nn.Linear(hidden_dim, NUM_CLS)
        self.reg_head = nn.Linear(hidden_dim, num_reg_tasks)

    def forward(self, x, edge_index):
        stack   = torch.stack([e(x, edge_index) for e in self.experts], dim=2)
        w_cls   = F.softmax(self.gate_cls(x), dim=1)
        w_reg   = F.softmax(self.gate_reg(x), dim=1)
        out_cls = self.dropout(torch.einsum('nhk,nk->nh', stack, w_cls))
        out_reg = self.dropout(torch.einsum('nhk,nk->nh', stack, w_reg))
        return self.cls_head(out_cls), self.reg_head(out_reg)


# ============================================================
# STL MODEL — CLS head 
# ============================================================
class STL_MMoE_GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_experts=4,
                 dropout_p=0.3, task_type='cls'):
        super().__init__()
        self.task_type = task_type
        self.experts   = nn.ModuleList(
            [GCNExpert(input_dim, hidden_dim) for _ in range(num_experts)]
        )
        self.gate    = nn.Linear(input_dim, num_experts)
        self.dropout = nn.Dropout(dropout_p)
        out_dim = NUM_CLS if task_type == 'cls' else 1
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x, edge_index):
        stack = torch.stack([e(x, edge_index) for e in self.experts], dim=2)
        w     = F.softmax(self.gate(x), dim=1)
        feat  = self.dropout(torch.einsum('nhk,nk->nh', stack, w))
        return self.head(feat)  


# ============================================================
# MODEL METRICS
# ============================================================
def get_model_metrics(model, input_dim, hidden_dim, num_experts, avg_nodes=50):
    tp  = sum(p.numel() for p in model.parameters())
    trp = sum(p.numel() for p in model.parameters() if p.requires_grad)
    mb  = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024**2)
    ae  = 3 * avg_nodes
    fe  = num_experts * (2*ae*input_dim*hidden_dim + 2*ae*hidden_dim*hidden_dim)
    fg  = 2 * avg_nodes * input_dim * num_experts
    fh  = 2 * avg_nodes * hidden_dim * 5
    tf  = fe + fg + fh
    def hr(n):
        if n>=1e9: return f"{n/1e9:.2f}G"
        if n>=1e6: return f"{n/1e6:.2f}M"
        if n>=1e3: return f"{n/1e3:.2f}K"
        return str(int(n))
    return {'total_params':tp,'trainable_params':trp,
            'model_size_mb':mb,'flops':tf,'flops_readable':hr(tf)}
