"""Data loading, chronological split, per-file scaling, sliding windows
and dataset description (class / target distributions)."""

import os, glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset
from sklearn.preprocessing import MinMaxScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from fciq.config import (BASEPATH, DATA_GLOB, N_STEPS, FEATURES, REG_TARGETS, UNITS, CLS_TARGET,
                         BATCH_SIZE, PIN_MEMORY, USE_POS_WEIGHT)


def create_windows(df, n_steps):
    if len(df) < n_steps + 1:
        return np.array([]), np.array([]), np.array([])
    Xv = df[FEATURES].values; Yv = df[REG_TARGETS].values; Cv = df[CLS_TARGET].values
    X = np.stack([Xv[i:i + n_steps] for i in range(len(df) - n_steps)])
    y_reg = Yv[n_steps:]
    y_cls = Cv[n_steps:].reshape(-1, 1)
    return X, y_reg, y_cls




def load_data():
    """Returns a dict with the datasets / loaders, per-file test arrays (for the
    inverse transform) and the BCE pos_weight. Also writes the dataset description."""
    print("\n" + "=" * 80 + "\nLOADING DATA\n" + "=" * 80)
    csv_files = sorted(glob.glob(DATA_GLOB))
    if len(csv_files) == 0:
        raise FileNotFoundError(f"No CSV files found at {DATA_GLOB}")
    print(f"Found {len(csv_files)} dataset files")

    train_datasets, val_datasets, test_datasets = [], [], []
    test_parts = []          # [R1] per-file test arrays + scaler -> inverse transform
    dist_rows = []           # [R1] original-unit targets per split (for distribution plots)
    class_rows = []          # [R2] class distribution per split / file

    for file in csv_files:
        df = pd.read_csv(file)
        name = os.path.basename(file).replace(".csv", "")
        df.replace('-', np.nan, inplace=True)
        cols = list(dict.fromkeys(FEATURES + REG_TARGETS + [CLS_TARGET]))
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        df.dropna(subset=cols, inplace=True)
        df.reset_index(drop=True, inplace=True)

        n = len(df); train_end = int(0.8 * n); val_end = int(0.9 * n)
        splits = {'train': df[:train_end].copy(), 'val': df[train_end:val_end].copy(),
                  'test': df[val_end:].copy()}
        print(f"{name}: {n} rows | train {len(splits['train'])} val {len(splits['val'])} "
              f"test {len(splits['test'])}")
        if len(splits['train']) == 0:
            continue

        # window targets in ORIGINAL units (rows from N_STEPS onwards = targets of the windows)
        for sp, d in splits.items():
            if len(d) > N_STEPS:
                t = d[REG_TARGETS + [CLS_TARGET]].iloc[N_STEPS:].copy()
                t['split'] = sp; t['file'] = name
                dist_rows.append(t)
                vc = t[CLS_TARGET].astype(int).value_counts()
                class_rows.append({'file': name, 'split': sp, 'n': len(t),
                                   'n_class0': int(vc.get(0, 0)), 'n_class1': int(vc.get(1, 0))})

        scaler_X = MinMaxScaler().fit(splits['train'][FEATURES])
        scaler_y = MinMaxScaler().fit(splits['train'][REG_TARGETS])
        for sp in splits:
            if len(splits[sp]) > 0:
                d = splits[sp]
                Xs = scaler_X.transform(d[FEATURES]); Ys = scaler_y.transform(d[REG_TARGETS])
                d.loc[:, FEATURES] = Xs
                d.loc[:, REG_TARGETS] = Ys

        for sp, store in [('train', train_datasets), ('val', val_datasets), ('test', test_datasets)]:
            X, yr, yc = create_windows(splits[sp], N_STEPS)
            if X.size == 0: continue
            ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                               torch.tensor(yr, dtype=torch.float32),
                               torch.tensor(yc, dtype=torch.float32))
            store.append(ds)
            if sp == 'test':
                test_parts.append({'name': name, 'X': X.astype(np.float32), 'y_reg': yr,
                                   'y_cls': yc.ravel(), 'scaler_y': scaler_y})

    if not (train_datasets and val_datasets and test_datasets):
        raise ValueError("Train / val / test split is empty!")

    train_ds_all = ConcatDataset(train_datasets)
    val_ds_all = ConcatDataset(val_datasets)
    test_ds_all = ConcatDataset(test_datasets)
    val_loader = DataLoader(val_ds_all, batch_size=BATCH_SIZE, shuffle=False, pin_memory=PIN_MEMORY)
    test_loader = DataLoader(test_ds_all, batch_size=BATCH_SIZE * 10, shuffle=False, pin_memory=PIN_MEMORY)
    print(f"Windows — train {len(train_ds_all)}  val {len(val_ds_all)}  test {len(test_ds_all)}")

    # ── [R1][R2] Dataset description: class distribution + target distributions ──
    class_df = pd.DataFrame(class_rows)
    tot = class_df.groupby('split', sort=False)[['n', 'n_class0', 'n_class1']].sum().reset_index()
    tot['file'] = 'ALL'
    class_df = pd.concat([class_df, tot], ignore_index=True)
    class_df['pct_class1'] = 100 * class_df['n_class1'] / class_df['n']
    class_df.to_csv(f"{BASEPATH}/distributions/class_distribution.csv", index=False)
    print("\nClass distribution (all files):")
    print(tot.assign(pct_class1=100 * tot['n_class1'] / tot['n']).to_string(index=False))

    dist_df = pd.concat(dist_rows, ignore_index=True)
    desc = dist_df.groupby('split', sort=False)[REG_TARGETS].describe(
        percentiles=[.05, .25, .5, .75, .95]).T
    desc.to_csv(f"{BASEPATH}/distributions/target_statistics.csv")
    dist_df.groupby('file')[REG_TARGETS].describe().T.to_csv(
        f"{BASEPATH}/distributions/target_statistics_per_file.csv")

    fig, axes = plt.subplots(2, len(REG_TARGETS), figsize=(6 * len(REG_TARGETS), 9))
    for j, tname in enumerate(REG_TARGETS):
        for sp, c in zip(['train', 'val', 'test'], ['tab:blue', 'tab:orange', 'tab:green']):
            v = dist_df.loc[dist_df.split == sp, tname].values
            if len(v) == 0: continue
            sns.histplot(v, ax=axes[0, j], stat='density', bins=60, kde=True, color=c,
                         alpha=0.35, label=sp, element='step')
            xs = np.sort(v)
            axes[1, j].plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=c, label=sp)
        axes[0, j].set_title(f'{tname} — histogram + KDE'); axes[0, j].set_xlabel(f'{tname} [{UNITS[tname]}]')
        axes[1, j].set_title(f'{tname} — empirical CDF'); axes[1, j].set_xlabel(f'{tname} [{UNITS[tname]}]')
        axes[1, j].set_ylabel('CDF')
        for a in axes[:, j]:
            a.legend(); a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(f"{BASEPATH}/distributions/target_distributions.png", dpi=150); plt.close()

    plt.figure(figsize=(6, 4))
    sns.barplot(data=tot.melt(id_vars='split', value_vars=['n_class0', 'n_class1']),
                x='split', y='value', hue='variable')
    plt.title('Class distribution (FCIQ)'); plt.ylabel('# windows'); plt.tight_layout()
    plt.savefig(f"{BASEPATH}/distributions/class_distribution.png", dpi=150); plt.close()

    # [v2] pos_weight from TRAIN windows only (used only if USE_POS_WEIGHT)
    _tr = tot[tot.split == 'train'].iloc[0]
    POS_WEIGHT = torch.tensor(float(_tr['n_class0']) / max(1.0, float(_tr['n_class1'])))
    print(f"pos_weight (train n_neg/n_pos) = {POS_WEIGHT.item():.3f}  | used: {USE_POS_WEIGHT}")



    return {'train_ds': train_ds_all, 'val_ds': val_ds_all, 'test_ds': test_ds_all,
            'val_loader': val_loader, 'test_loader': test_loader,
            'test_parts': test_parts, 'pos_weight': POS_WEIGHT}
