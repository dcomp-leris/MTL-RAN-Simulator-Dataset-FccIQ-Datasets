# ============================================================
# FCIQ dataset — MTL vs STL (LSTM-based)  — REVISED for reviewers
# ------------------------------------------------------------
# Changes w.r.t. the original script (see the "REVIEW" tags):
#   [R1] Regression metrics in ORIGINAL units (dB / dBm) after inverse
#        transform: MAE, RMSE, NMAE, NRMSE, R², and MAPE/SMAPE only where
#        mathematically valid (target one-signed and away from zero).
#        Each test file has its own MinMaxScaler, so inverse transform is
#        done per file (the original concatenated test_loader cannot do this).
#   [R1] Distributions of the target KPIs (hist+KDE and CDF) per split,
#        plus a CDF of absolute errors in dB for every model.
#   [R2] Classification: class distribution per split, precision, recall,
#        F1, macro-F1, balanced accuracy, specificity, FNR/FPR, MCC,
#        ROC-AUC, PR-AUC and confusion matrices.
#   [R4] Multiple seeds -> mean ± std, 95% CI, paired t-test / Wilcoxon
#        against a reference model.
#   [fix] Inference time measured with torch.cuda.synchronize().
#   [fix] Non-numeric strings are coerced to NaN before dropna.
#   [fix] Plot label: the UW weight is 1/(1+σ²), not 1/σ².
#   [v2] 'mmoe' = the ORIGINAL MMoE architecture of the paper (MMOEModel, unchanged).
#   [v2] Training protocol, IDENTICAL for all models: grad clipping, ReduceLROnPlateau,
#        checkpoint selection on validation macro-F1, decision threshold tuned on
#        VALIDATION, optional BCE pos_weight (train class ratio).
#
# NOTE: reg_criterion is SmoothL1Loss (Huber, beta=1). For targets in [0,1]
#       SmoothL1 = 0.5 * squared error, i.e. the "loss" columns are HALF of
#       the MSE. The new 'mse_norm' column is the real MSE in normalized space.
# ============================================================
#
# Usage (from the repository root):   python -u -m fciq.run_experiments
# ============================================================

import os, time, json, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from fciq.config import *
from fciq.metrics import (regression_metrics, classification_metrics,
                          summarize_over_seeds, paired_tests)
from fciq.models import UncertaintyWeighting, get_model
from fciq.data import load_data
from fciq.train import (calculate_model_metrics_thop, calculate_inference_time, train_one_epoch,
                        validate_model, best_threshold, selection_score, predict_test_parts)

warnings.filterwarnings('ignore')
print(f"Using device: {DEVICE}")
for sub in ['loss_curves', 'test_curves', 'confusion_matrices', 'distributions', 'stats']:
    os.makedirs(f"{BASEPATH}/{sub}", exist_ok=True)


def plot_confusion_matrix(cm, title, filename, normalize=False):
    plt.figure(figsize=(6, 5))
    data = cm.astype(float) / cm.sum(axis=1, keepdims=True) if normalize else cm
    sns.heatmap(data, annot=True, fmt='.3f' if normalize else 'd', cmap='Blues',
                xticklabels=['No interference', 'Interference'],
                yticklabels=['No interference', 'Interference'])
    plt.title(title); plt.ylabel('True label'); plt.xlabel('Predicted label')
    plt.tight_layout(); plt.savefig(filename, dpi=150, bbox_inches='tight'); plt.close()




# ============================================================
# Load data
# ============================================================
D = load_data()
train_ds_all, val_loader, test_loader = D['train_ds'], D['val_loader'], D['test_loader']
test_parts, POS_WEIGHT = D['test_parts'], D['pos_weight']


# ============================================================
# Main loop: seeds × models
# ============================================================
per_seed_rows = []
cm_store = {}               # (model) -> summed confusion matrix over seeds
plot_preds = {}             # model -> predictions of PLOT_SEED (for error-CDF plots)

for seed in SEEDS:
    for model_name in MODELS_TO_TRAIN:
        print("\n" + "=" * 80 + f"\nSEED {seed} — TRAINING {model_name.upper()}\n" + "=" * 80)
        set_seed(seed)
        g = torch.Generator(); g.manual_seed(seed)
        train_loader = DataLoader(train_ds_all, batch_size=BATCH_SIZE, shuffle=True,
                                  pin_memory=PIN_MEMORY, generator=g)

        model = get_model(model_name, len(FEATURES), HIDDEN_SIZE, DROPOUT, NUM_EXPERTS).to(DEVICE)
        mm = calculate_model_metrics_thop(model, len(FEATURES), N_STEPS, DEVICE)
        reg_criterion = nn.SmoothL1Loss()
        cls_criterion = (nn.BCEWithLogitsLoss(pos_weight=POS_WEIGHT.to(DEVICE)) if USE_POS_WEIGHT
                         else nn.BCEWithLogitsLoss())
        uw = UncertaintyWeighting(NUM_TASKS, ['reg', 'reg', 'reg', 'cls']).to(DEVICE)
        optimizer = torch.optim.Adam(list(model.parameters()) + list(uw.parameters()), lr=LR, weight_decay=WD)
        scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=SCHED_FACTOR, patience=SCHED_PATIENCE) if USE_SCHEDULER else None)

        best_loss, best_epoch, best_state, best_uw_state, bad = 1e12, 0, None, None, 0
        hist = {k: [] for k in ['train_loss', 'val_total_loss', 'val_reg_loss', 'val_cls_loss',
                                'val_rsrp', 'val_rsrq', 'val_sinr', 'val_acc',
                                'uw_rsrp', 'uw_rsrq', 'uw_sinr', 'uw_cls']}
        t0 = time.perf_counter()
        for epoch in range(EPOCHS):
            tr = train_one_epoch(model, train_loader, optimizer, DEVICE, reg_criterion, cls_criterion, uw)
            vl = validate_model(model, val_loader, DEVICE, reg_criterion, cls_criterion)
            hist['train_loss'].append(tr['total_loss'])
            for k, key in zip(['uw_rsrp', 'uw_rsrq', 'uw_sinr', 'uw_cls'], range(4)):
                hist[k].append(tr['uw_weights'][f'task_{key}_weight'])
            hist['val_total_loss'].append(vl['total_loss'])
            hist['val_reg_loss'].append(vl['regression_loss_total'])
            hist['val_cls_loss'].append(vl['classification_loss'])
            for n in REG_TARGETS: hist[f'val_{n.lower()}'].append(vl['regression_losses'][n])
            hist['val_acc'].append(vl['accuracy'])

            score = selection_score(vl)
            if scheduler is not None:
                scheduler.step(score)
            if score < best_loss:
                best_loss, best_epoch, bad = score, epoch, 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_uw_state = {k: v.cpu().clone() for k, v in uw.state_dict().items()}
            else:
                bad += 1
            if epoch % max(1, EPOCHS // 10) == 0:
                print(f"Ep {epoch + 1}/{EPOCHS} | Train {tr['total_loss']:.5f} | "
                      f"Val {vl['total_loss']:.5f} | Acc {vl['accuracy']:.2f}% | Best {best_epoch}")
            if PATIENCE is not None and bad >= PATIENCE:
                print(f"Early stop @ {epoch + 1}"); break
        train_time = time.perf_counter() - t0

        model.load_state_dict(best_state); uw.load_state_dict(best_uw_state)
        torch.save({'model': best_state, 'uncertainty_weighter': best_uw_state},
                   os.path.join(BASEPATH, f"best_{model_name}_seed{seed}.pt"))

        avg_inf = calculate_inference_time(model, test_loader, DEVICE, num_runs=100)
        # [v2] threshold from VALIDATION predictions of the selected checkpoint
        vbest = validate_model(model, val_loader, DEVICE, reg_criterion, cls_criterion)
        thr = best_threshold(vbest['cls_true'], vbest['cls_prob']) if TUNE_THRESHOLD else 0.5
        test_res = validate_model(model, test_loader, DEVICE, reg_criterion, cls_criterion)
        P = predict_test_parts(model, test_parts, DEVICE)

        lv = uw.log_vars.detach().cpu().numpy()
        s2 = np.log1p(np.exp(lv)); w = 1.0 / (1.0 + s2)

        row = {'seed': seed, 'model': model_name,
               # ---- original columns (normalized space, SmoothL1) ----
               'total_test_loss': test_res['total_loss'],
               'regression_loss_total': test_res['regression_loss_total'],
               'classification_loss': test_res['classification_loss'],
               'rsrp_loss': test_res['regression_losses']['RSRP'],
               'rsrq_loss': test_res['regression_losses']['RSRQ'],
               'sinr_loss': test_res['regression_losses']['SINR'],
               'best_epoch': best_epoch, 'best_val_selection_score': best_loss,
               'select_on': SELECT_ON, 'cls_threshold': thr,
               'training_time_s': train_time,
               'avg_inference_ms': avg_inf * 1000 if avg_inf else np.nan,
               'total_params': mm['total_params'], 'model_size_mb': mm['model_size_mb'],
               'flops': mm['flops'], 'flops_readable': mm['flops_readable']}
        for k, n in enumerate(['rsrp', 'rsrq', 'sinr', 'cls']):
            row[f'uw_weight_{n}'] = float(w[k]); row[f'uw_sigma2_{n}'] = float(s2[k])

        # [R1] regression metrics
        for k, n in enumerate(REG_TARGETS):
            row[f'{n}_mse_norm'] = float(np.mean((P['y_pred_norm'][:, k] - P['y_true_norm'][:, k]) ** 2))
            for mk, mv in regression_metrics(P['y_true'][:, k], P['y_pred'][:, k]).items():
                row[f'{n}_{mk}'] = mv
        # [R2] classification metrics
        cm_ = classification_metrics(P['cls_true'], P['cls_prob'], thr=thr)
        for mk, mv in cm_.items():
            row[f'cls_{mk}'] = mv
        cm05 = classification_metrics(P['cls_true'], P['cls_prob'], thr=0.5)   # also report thr=0.5
        for mk in ['accuracy', 'macro_f1', 'balanced_accuracy']:
            row[f'cls_{mk}_thr05'] = cm05[mk]
        per_seed_rows.append(row)
        cm_mat = np.array([[cm_['tn'], cm_['fp']], [cm_['fn'], cm_['tp']]])
        cm_store[model_name] = cm_store.get(model_name, 0) + cm_mat

        print(f"  Acc {cm_['accuracy']:.4f} | macro-F1 {cm_['macro_f1']:.4f} | "
              f"BalAcc {cm_['balanced_accuracy']:.4f} | Recall {cm_['recall']:.4f} | "
              + " | ".join(f"{n} MAE {row[f'{n}_mae']:.3f} {UNITS[n]}" for n in REG_TARGETS))

        # ---- detailed plots only for PLOT_SEED ----
        if seed == PLOT_SEED:
            plot_preds[model_name] = P
            pd.DataFrame({'file': P['file'],
                          **{f'{n}_true': P['y_true'][:, k] for k, n in enumerate(REG_TARGETS)},
                          **{f'{n}_pred': P['y_pred'][:, k] for k, n in enumerate(REG_TARGETS)},
                          'cls_true': P['cls_true'], 'cls_prob': P['cls_prob']}
                         ).to_csv(f"{BASEPATH}/test_curves/{model_name}_seed{seed}_predictions.csv", index=False)
            for k, n in enumerate(REG_TARGETS):
                plt.figure(figsize=(20, 5))
                plt.plot(P['y_true'][:, k], 'g:', label='ground truth', linewidth=2)
                plt.plot(P['y_pred'][:, k], 'r-', label='prediction', linewidth=1.5)
                plt.xlabel('Test sample'); plt.ylabel(f'{n} [{UNITS[n]}]'); plt.legend(); plt.grid(alpha=0.3)
                plt.title(f'{model_name.upper()} — {n} (MAE={row[f"{n}_mae"]:.3f} {UNITS[n]})')
                plt.savefig(f"{BASEPATH}/test_curves/{model_name}_{n}.png", dpi=150, bbox_inches='tight'); plt.close()
            plot_confusion_matrix(cm_mat, f'{model_name.upper()} (seed {seed})',
                                  f"{BASEPATH}/confusion_matrices/cm_{model_name}_seed{seed}.png")
            with open(f"{BASEPATH}/confusion_matrices/report_{model_name}_seed{seed}.txt", 'w') as f:
                f.write(classification_report(P['cls_true'].astype(int), (P['cls_prob'] >= thr).astype(int),
                                              labels=[0, 1], target_names=['No interference', 'Interference'],
                                              digits=4, zero_division=0))
            fig, ax = plt.subplots(3, 2, figsize=(15, 12)); ax = ax.ravel()
            ax[0].plot(hist['train_loss'], 'b-', label='Train (UW)'); ax[0].plot(hist['val_total_loss'], 'r-', label='Val')
            ax[0].set_title('Total loss')
            for n, c in zip(REG_TARGETS, 'rgb'): ax[1].plot(hist[f'val_{n.lower()}'], c, label=n)
            ax[1].set_title('Val regression losses (SmoothL1, normalized)')
            ax[2].plot(hist['val_acc'], 'purple'); ax[2].set_title('Val accuracy (%)')
            ax[3].plot(hist['val_reg_loss'], 'b-', label='Regression'); ax[3].plot(hist['val_cls_loss'], 'r-', label='Classification')
            ax[3].set_title('Reg vs Cls loss')
            for kk, c in zip(['uw_rsrp', 'uw_rsrq', 'uw_sinr', 'uw_cls'], ['r-', 'g-', 'b-', 'k--']):
                ax[4].plot(hist[kk], c, label=kk.replace('uw_', '').upper())
            ax[4].set_title('UW weights 1/(1+σ²)')
            bars = ax[5].bar(['RSRP', 'RSRQ', 'SINR', 'CLS'], w, color=['red', 'green', 'blue', 'black'], alpha=0.7)
            for b, s in zip(bars, s2):
                ax[5].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f'σ²={s:.3f}', ha='center')
            ax[5].set_title('Final UW weights 1/(1+σ²)')
            for a in ax[:5]:
                a.axvline(best_epoch, color='orange', linestyle='--'); a.set_xlabel('Epoch'); a.grid(alpha=.3)
                if a.get_legend_handles_labels()[0]: a.legend(fontsize=8)
            plt.suptitle(f'{model_name.upper()} (seed {seed})'); plt.tight_layout()
            plt.savefig(f"{BASEPATH}/loss_curves/{model_name}_loss_curves.png", dpi=150, bbox_inches='tight'); plt.close()

    # save after every seed (safe if Colab disconnects)
    pd.DataFrame(per_seed_rows).to_csv(f"{BASEPATH}/stats/per_seed_results.csv", index=False)


# ============================================================
# [R4] Aggregation over seeds + significance tests
# ============================================================
res = pd.DataFrame(per_seed_rows)
res.to_csv(f"{BASEPATH}/stats/per_seed_results.csv", index=False)

metric_cols = [c for c in res.columns if c not in ('seed', 'model', 'flops_readable',
                                                   'select_on')]
summary = summarize_over_seeds(res, ['model'], metric_cols)
summary.to_csv(f"{BASEPATH}/stats/summary_mean_std_ci.csv", index=False)

# compact paper-ready table (mean ± std)
key_metrics = (['cls_accuracy', 'cls_macro_f1', 'cls_balanced_accuracy', 'cls_precision',
                'cls_recall', 'cls_f1', 'cls_roc_auc', 'cls_pr_auc']
               + [f'{n}_{m}' for n in REG_TARGETS for m in ['mae', 'rmse', 'nrmse_range', 'r2', 'mape']]
               + ['total_params', 'training_time_s', 'avg_inference_ms'])
paper = summary[['model', 'n_seeds'] + [f'{m}_fmt' for m in key_metrics if f'{m}_fmt' in summary.columns]]
paper.columns = [c.replace('_fmt', '') for c in paper.columns]
paper.to_csv(f"{BASEPATH}/stats/paper_table_mean_std.csv", index=False)
print("\n" + "=" * 80 + "\nMEAN ± STD OVER SEEDS\n" + "=" * 80)
print(paper.T.to_string(header=False))

test_metrics = (['cls_accuracy', 'cls_macro_f1', 'cls_balanced_accuracy', 'cls_recall', 'cls_f1']
                + [f'{n}_{m}' for n in REG_TARGETS for m in ['mae', 'rmse']])
if REFERENCE_MODEL in res['model'].values and res['seed'].nunique() > 1:
    sig = paired_tests(res, 'model', REFERENCE_MODEL, test_metrics)
    sig.to_csv(f"{BASEPATH}/stats/paired_tests_vs_{REFERENCE_MODEL}.csv", index=False)
    print(f"\nPaired tests vs {REFERENCE_MODEL} (p<0.05 = significant):")
    print(sig[sig.metric.isin(['cls_accuracy', 'cls_macro_f1'])].to_string(index=False))
    if res['seed'].nunique() < 6:
        print("NOTE: with <6 seeds the two-sided Wilcoxon test can never reach p<0.05; "
              "use the paired t-test or run >=10 seeds.")

# confusion matrices summed over seeds (normalized per true class)
for m, cmm in cm_store.items():
    plot_confusion_matrix(cmm, f'{m.upper()} — all seeds (row-normalized)',
                          f"{BASEPATH}/confusion_matrices/cm_{m}_allseeds_norm.png", normalize=True)

# [R1] CDF of absolute error in physical units (PLOT_SEED), all models
fig, axes = plt.subplots(1, len(REG_TARGETS), figsize=(6 * len(REG_TARGETS), 4.5))
for k, n in enumerate(REG_TARGETS):
    for m, P in plot_preds.items():
        e = np.sort(np.abs(P['y_pred'][:, k] - P['y_true'][:, k]))
        axes[k].plot(e, np.arange(1, len(e) + 1) / len(e), label=m)
    axes[k].set_xlabel(f'|error| [{UNITS[n]}]'); axes[k].set_ylabel('CDF')
    axes[k].set_title(f'{n} absolute error (seed {PLOT_SEED})'); axes[k].grid(alpha=.3); axes[k].legend()
plt.tight_layout(); plt.savefig(f"{BASEPATH}/test_curves/abs_error_cdf.png", dpi=150); plt.close()

# comparison bar plot with error bars (mean ± std)
plot_metrics = [('cls_accuracy', 'Accuracy'), ('cls_macro_f1', 'Macro-F1')] + \
               [(f'{n}_mae', f'{n} MAE [{UNITS[n]}]') for n in REG_TARGETS] + [('training_time_s', 'Training time [s]')]
fig, axes = plt.subplots(2, 3, figsize=(18, 10)); axes = axes.ravel()
for a, (m, t) in zip(axes, plot_metrics):
    if f'{m}_mean' not in summary.columns: continue
    a.bar(summary['model'], summary[f'{m}_mean'], yerr=summary[f'{m}_std'], capsize=4)
    a.set_title(t + ' (mean ± std)'); a.tick_params(axis='x', rotation=45); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{BASEPATH}/model_comparison.png", dpi=150); plt.close()

print("\n" + "=" * 80 + "\nDONE\n" + "=" * 80)
print(f"Per-seed results  : {BASEPATH}/stats/per_seed_results.csv")
print(f"Mean±std / CI95   : {BASEPATH}/stats/summary_mean_std_ci.csv")
print(f"Paper table       : {BASEPATH}/stats/paper_table_mean_std.csv")
print(f"Significance tests: {BASEPATH}/stats/paired_tests_vs_{REFERENCE_MODEL}.csv")
print(f"Distributions     : {BASEPATH}/distributions/")
