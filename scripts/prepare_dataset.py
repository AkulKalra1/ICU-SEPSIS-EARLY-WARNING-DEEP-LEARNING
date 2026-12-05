"""
prepare_dataset.py
==================
Builds data/patient_vitals.csv from REAL ICU data: the PhysioNet / Computing in Cardiology Challenge 2019
sepsis dataset (40,336 ICU stays, hourly records).

    python scripts/prepare_dataset.py --raw path/to/Dataset.csv

ONE ROW = ONE 24-HOUR WINDOW  ->  columns: patient_id, then 24 hours x 13 features (hr_t0 ... seen_platelets_t23), label

Features per hour (13):
  * 5 vitals ........ hr, sbp, spo2, rr, temp
  * 4 blood tests ... lactate, wbc, creatinine, platelets   (log1p-transformed, they are very skewed)
  * 4 "lab seen" flags: 1 once that blood test has been taken at least once so far in the stay, else 0.
    (Labs are only drawn a few times per stay. Without these flags a neural net cannot tell
     "not measured yet" from "measured and normal".)
Missing values: last known reading is carried forward within the patient's own stay (forward fill);
anything never measured is filled with the median. Every channel is winsorised to its 0.5-99.5 percentile.

Labels (label = 1 Critical / 0 Stable):
  * Critical  : patient who developed sepsis. Windows END at the first hour PhysioNet marks as sepsis
                (6 hours BEFORE clinical onset) and at each of the next 5 hours that are still marked as sepsis,
                so each critical patient gives up to 6 windows.
  * Stable    : patient who never developed sepsis. 3 windows each, whose end-hour is matched to the critical
                patients' end-hours (so "how long they have been in ICU" cannot be a shortcut).
  * Classes are balanced (about 9,900 windows each).

Because one patient gives several windows, the notebook splits train/validation/test BY patient_id
(no patient ever appears in two sets), which is the leakage-free way to do it.
"""
import argparse
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="data/Dataset.csv")
ap.add_argument("--out", default="data/patient_vitals.csv")
ap.add_argument("--extra_hours", type=int, default=5)       # extra critical windows after the first sepsis hour
ap.add_argument("--stable_windows", type=int, default=3)    # windows per stable patient
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

T = 24
VITALS = {"HR": "hr", "SBP": "sbp", "O2Sat": "spo2", "Resp": "rr", "Temp": "temp"}
LABS = {"Lactate": "lactate", "WBC": "wbc", "Creatinine": "creatinine", "Platelets": "platelets"}
RAW = list(VITALS) + list(LABS)
rng = np.random.default_rng(a.seed)

df = pd.read_csv(a.raw, dtype={"Patient_ID": str})
df = df.sort_values(["Patient_ID", "ICULOS"]).reset_index(drop=True)
for c in LABS:                                              # flag: lab taken at least once so far
    df["seen_" + c] = df[c].notna().groupby(df.Patient_ID).cummax().astype(float)
med = df[RAW].median()
df[RAW] = df.groupby("Patient_ID")[RAW].ffill()
df[RAW] = df[RAW].fillna(med)
for c in LABS:
    df[c] = np.log1p(df[c].clip(lower=0))
for c in RAW:
    lo, hi = df[c].quantile([0.005, 0.995])
    df[c] = df[c].clip(lo, hi)
FEAT = RAW + ["seen_" + c for c in LABS]                    # 13 channels

groups = dict(tuple(df.groupby("Patient_ID", sort=False)))
crit, crit_end = [], []
for pid, g in groups.items():
    lab = g.SepsisLabel.to_numpy()
    if lab.max() == 1:
        e0 = int(np.argmax(lab == 1))
        for k in range(a.extra_hours + 1):
            e = e0 + k
            if T - 1 <= e < len(g) and lab[e] == 1:
                crit.append((pid, e)); crit_end.append(e)
crit_end = np.array(crit_end)

stable_pat = [(p, len(g)) for p, g in groups.items() if g.SepsisLabel.max() == 0 and len(g) >= T]
rng.shuffle(stable_pat)
stable = []
for pid, L in stable_pat:
    ok = crit_end[crit_end <= L - 1]
    for _ in range(a.stable_windows):
        stable.append((pid, int(rng.choice(ok))))
    if len(stable) >= len(crit):
        break
stable = stable[:len(crit)]
print(f"critical windows: {len(crit)} from {len({p for p, _ in crit})} patients | "
      f"stable windows: {len(stable)} from {len({p for p, _ in stable})} patients")

rows = []
for (pid, e), y in [(c, 1) for c in crit] + [(s, 0) for s in stable]:
    w = groups[pid].iloc[e - T + 1: e + 1][FEAT].to_numpy()          # (24, 13), hour-major
    rows.append([pid] + list(np.round(w.reshape(-1), 3)) + [y])
names = {**VITALS, **LABS}
short = [names[c] for c in RAW] + ["seen_" + names[c] for c in LABS]
cols = ["patient_id"] + [f"{n}_t{t}" for t in range(T) for n in short] + ["label"]
out = pd.DataFrame(rows, columns=cols)
out["label"] = out["label"].astype(int)
out = out.sample(frac=1, random_state=a.seed).reset_index(drop=True)
out.to_csv(a.out, index=False)
print(out.shape, out.label.value_counts().to_dict(), "| patients:", out.patient_id.nunique())
