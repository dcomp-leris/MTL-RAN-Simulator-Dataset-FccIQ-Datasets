"""Model statistics, inference timing, training / validation loops,
threshold selection and per-file test prediction."""

import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from fciq.config import REG_TARGETS, GRAD_CLIP, SELECT_ON

try:
    from thop import profile, clever_format
    HAS_THOP = True
except Exception:
    HAS_THOP = False


def calculate_model_metrics_thop(model, input_size, seq_len, device):
    metrics = {
        'total_params': sum(p.numel() for p in model.parameters()),
        'trainable_params': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'model_size_mb': sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2),
        'flops': None, 'flops_readable': "N/A"}
    if HAS_THOP:
        try:
            dummy_input = torch.randn(1, seq_len, input_size).to(device)
            flops, params = profile(model, inputs=(dummy_input,), verbose=False)
            metrics['flops'] = flops
            metrics['flops_readable'], _ = clever_format([flops, params], "%.3f")
        except Exception as e:
            print("thop error:", e)
    return metrics


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


def calculate_inference_time(model, test_loader, device, num_runs=100):
    """[fix] average per-sample latency (s), with CUDA synchronisation."""
    model.eval()
    sample_batch = None
    for batch in test_loader:
        sample_batch = batch[0].to(device); break
    if sample_batch is None:
        return None
    bs = sample_batch.size(0)
    times = []
    with torch.no_grad():
        for _ in range(5):
            model(sample_batch)
        _sync(device)
        for _ in range(num_runs):
            t0 = time.perf_counter()
            model(sample_batch)
            _sync(device)
            times.append((time.perf_counter() - t0) / bs)
    return float(np.mean(times))



def train_one_epoch(model, loader, optimizer, device, reg_criterion, cls_criterion, uw):
    model.train(); uw.train()
    tot = 0.0; acc_w = None; count = 0
    for X, yr, yc in loader:
        count += 1
        X, yr = X.to(device), yr.to(device)
        yc = yc.to(device).float().squeeze(-1)
        optimizer.zero_grad()
        reg_pred, cls_pred = model(X)
        losses = [reg_criterion(reg_pred[:, k], yr[:, k]) for k in range(3)]
        losses.append(cls_criterion(cls_pred.squeeze(-1), yc))
        loss, bw = uw(losses)
        if hasattr(model, 'get_cross_stitch_reg'):
            loss = loss + model.get_cross_stitch_reg()
        loss.backward()
        if GRAD_CLIP is not None:
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(uw.parameters()), GRAD_CLIP)
        optimizer.step()
        tot += loss.item()
        if acc_w is None: acc_w = dict(bw)
        else:
            for k in bw: acc_w[k] += bw[k]
    if count == 0: return None
    return {'total_loss': tot / count, 'uw_weights': {k: v / count for k, v in acc_w.items()}}


def validate_model(model, loader, device, reg_criterion, cls_criterion):
    model.eval()
    tot = tot_reg = tot_cls = 0.0; correct = total = 0
    ind = {n: 0.0 for n in REG_TARGETS}; count = 0
    all_t, all_p = [], []
    with torch.no_grad():
        for X, yr, yc in loader:
            count += 1
            X, yr = X.to(device), yr.to(device)
            yc = yc.to(device).float().squeeze(-1)
            reg_pred, cls_pred = model(X)
            cp = cls_pred.squeeze(-1)
            all_t.append(yc.cpu().numpy()); all_p.append(torch.sigmoid(cp).cpu().numpy())
            rl = [reg_criterion(reg_pred[:, k], yr[:, k]) for k in range(3)]
            reg_loss = sum(rl) / 3.0
            cls_loss = cls_criterion(cp, yc)
            for k, n in enumerate(REG_TARGETS): ind[n] += rl[k].item()
            tot += (reg_loss + cls_loss).item(); tot_reg += reg_loss.item(); tot_cls += cls_loss.item()
            pred = (torch.sigmoid(cp) >= 0.5).long()
            total += yc.size(0); correct += (pred == yc.long()).sum().item()
    if count == 0: return None
    cls_true = np.concatenate(all_t).astype(int); cls_prob = np.concatenate(all_p)
    return {"total_loss": tot / count, "regression_loss_total": tot_reg / count,
            "classification_loss": tot_cls / count,
            "regression_losses": {k: v / count for k, v in ind.items()},
            "accuracy": 100 * correct / total if total else 0.0,
            "macro_f1": f1_score(cls_true, (cls_prob >= 0.5).astype(int), average='macro', zero_division=0),
            "cls_true": cls_true, "cls_prob": cls_prob}


def best_threshold(y_true, y_prob):
    """[v2] Threshold maximising macro-F1 on VALIDATION data."""
    ths = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, (y_prob >= t).astype(int), average='macro', zero_division=0) for t in ths]
    return float(ths[int(np.argmax(scores))])


def selection_score(vl):
    """[v2] Lower = better.  Same rule for every model."""
    if SELECT_ON == 'cls_loss':  return vl['classification_loss']
    if SELECT_ON == 'macro_f1':  return -vl['macro_f1']
    return vl['total_loss']


def predict_test_parts(model, parts, device, chunk=4096):
    """[R1] Predictions per test file, inverse-transformed with that file's scaler."""
    model.eval()
    out = {'y_true': [], 'y_pred': [], 'y_true_norm': [], 'y_pred_norm': [],
           'cls_true': [], 'cls_prob': [], 'file': []}
    with torch.no_grad():
        for p in parts:
            preds, probs = [], []
            for i in range(0, len(p['X']), chunk):
                xb = torch.from_numpy(p['X'][i:i + chunk]).to(device)
                r, c = model(xb)
                preds.append(r.cpu().numpy()); probs.append(torch.sigmoid(c.squeeze(-1)).cpu().numpy())
            rp = np.concatenate(preds); cp = np.concatenate(probs)
            out['y_pred_norm'].append(rp); out['y_true_norm'].append(p['y_reg'])
            out['y_pred'].append(p['scaler_y'].inverse_transform(rp))
            out['y_true'].append(p['scaler_y'].inverse_transform(p['y_reg']))
            out['cls_true'].append(p['y_cls']); out['cls_prob'].append(cp)
            out['file'].append(np.array([p['name']] * len(rp)))
    return {k: np.concatenate(v) for k, v in out.items()}
