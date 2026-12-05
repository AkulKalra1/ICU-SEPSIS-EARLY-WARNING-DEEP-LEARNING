"""
run_ablation.py - REAL ablation study (3 random seeds each) on the same patient-level split as the notebook.
    python scripts/run_ablation.py          ->  results/ablation.md
"""
import os, sys, numpy as np, pandas as pd, tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from tensorflow.keras import layers as L, models as M, regularizers

ROOT = os.path.join(os.path.dirname(__file__), "..")
df = pd.read_csv(os.path.join(ROOT, "data", "patient_vitals.csv"))
NF = (df.shape[1] - 2) // 24
X_raw = df.drop(["label", "patient_id"], axis=1).values; y = df["label"].values; g = df["patient_id"].values
tr, tmp = next(GroupShuffleSplit(1, test_size=0.30, random_state=42).split(X_raw, y, g))
va_r, te_r = next(GroupShuffleSplit(1, test_size=0.50, random_state=42).split(X_raw[tmp], y[tmp], g[tmp]))
va, te = tmp[va_r], tmp[te_r]
sc = StandardScaler().fit(X_raw[tr])
X = sc.transform(X_raw).reshape(-1, 24, NF).astype("float32")
VITALS_ONLY = list(range(5))                         # first 5 channels = vitals
NO_FLAGS = list(range(9))                            # vitals + labs, without the 4 lab-taken flags


def block(do, l2):
    r = regularizers.l2(l2) if l2 else None
    return r, do


def build(kind, dropout, l2, nf):
    r = regularizers.l2(1e-4) if l2 else None
    D = lambda p: [L.Dropout(p)] if dropout else []
    inp = [L.Input((24, nf))]
    if kind == "MLP":
        layers = inp + [L.Flatten(), L.Dense(64, activation="relu", kernel_regularizer=r)] + D(.3) + [L.Dense(16, activation="relu", kernel_regularizer=r), L.Dense(1, activation="sigmoid")]
    elif kind == "CNN":
        layers = inp + [L.Conv1D(32, 3, activation="relu", kernel_regularizer=r), L.MaxPooling1D(2)] + D(.25) + [L.Flatten(), L.Dense(24, activation="relu", kernel_regularizer=r)] + D(.3) + [L.Dense(1, activation="sigmoid")]
    elif kind == "LSTM":
        layers = inp + [L.LSTM(32, kernel_regularizer=r)] + D(.3) + [L.Dense(16, activation="relu", kernel_regularizer=r)] + D(.3) + [L.Dense(1, activation="sigmoid")]
    else:  # Hybrid
        layers = inp + [L.Conv1D(32, 3, activation="relu", kernel_regularizer=r), L.MaxPooling1D(2)] + D(.2) + [L.LSTM(32, kernel_regularizer=r)] + D(.3) + [L.Dense(16, activation="relu", kernel_regularizer=r), L.Dense(1, activation="sigmoid")]
    m = M.Sequential(layers); m.compile("adam", "binary_crossentropy", metrics=["accuracy"]); return m


EXPS = [
    ("A1", "Flat MLP (no time structure), Dropout+L2+ES", "MLP", 1, 1, 1, None),
    ("A2", "CNN only, no regularisation, no ES (30 epochs)", "CNN", 0, 0, 0, None),
    ("A3", "CNN only, Dropout+L2+ES", "CNN", 1, 1, 1, None),
    ("A4", "LSTM only, no regularisation, no ES (30 epochs)", "LSTM", 0, 0, 0, None),
    ("A5", "LSTM only, Dropout+L2+ES", "LSTM", 1, 1, 1, None),
    ("A6", "Hybrid, no regularisation, no ES (30 epochs)", "Hybrid", 0, 0, 0, None),
    ("A7", "Hybrid + Dropout only (+ES)", "Hybrid", 1, 0, 1, None),
    ("A8", "Hybrid + L2 only (+ES)", "Hybrid", 0, 1, 1, None),
    ("A9", "Hybrid, Dropout + L2 + ES (full model)", "Hybrid", 1, 1, 1, None),
    ("F1", "Full hybrid, 5 vitals only (no labs)", "Hybrid", 1, 1, 1, VITALS_ONLY),
    ("F2", "Full hybrid, vitals + 4 labs, no lab-taken flags", "Hybrid", 1, 1, 1, NO_FLAGS),
]
# channel selection works because the CSV is hour-major: 13 channels per hour (first 5 vitals, next 4 labs, last 4 flags)
rows = []
for code, desc, kind, do, l2, es, ch in EXPS:
    accs, aucs, f1s = [], [], []
    for seed in (1, 2, 3):
        tf.keras.utils.set_random_seed(seed)
        Xc = X if ch is None else X[:, :, ch]
        m = build(kind, do, l2, Xc.shape[2])
        cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)] if es else []
        m.fit(Xc[tr], y[tr], validation_data=(Xc[va], y[va]), epochs=30, batch_size=64, callbacks=cb, verbose=0)
        p = m.predict(Xc[te], verbose=0).ravel()
        accs.append(accuracy_score(y[te], p >= .5) * 100); aucs.append(roc_auc_score(y[te], p)); f1s.append(f1_score(y[te], p >= .5) * 100)
    rows.append((code, desc, np.mean(accs), np.std(accs), np.mean(f1s), np.mean(aucs), np.std(aucs)))
    print(code, desc, f"acc {np.mean(accs):.1f}+-{np.std(accs):.1f} auc {np.mean(aucs):.3f}", flush=True)

os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
with open(os.path.join(ROOT, "results", "ablation.md"), "w") as f:
    f.write("| ID | Experiment | Test Accuracy (%) | F1 (%) | ROC-AUC |\n| :-- | :-- | :-: | :-: | :-: |\n")
    for c, d, a, sa, f1, au, sau in rows:
        f.write(f"| {c} | {d} | {a:.1f} ± {sa:.1f} | {f1:.1f} | {au:.3f} ± {sau:.3f} |\n")
    f.write("\nMean ± std over 3 random seeds; same unseen test patients as the notebook.\n")
