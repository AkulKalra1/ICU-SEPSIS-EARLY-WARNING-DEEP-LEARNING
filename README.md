# Patient Health Monitoring — CNN, LSTM, Hybrid & Transformer on Real ICU Data (Sepsis Early Warning)

**Registration Number:** 2430010387  
**Submission:** Deep Learning Project Assignment (20 Marks)

**Dataset:** real ICU data, [PhysioNet / Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) (40,336 ICU stays).  
**Headline result:** on **754 completely unseen real patients**, the models predict sepsis **6 hours before clinical onset** with about **72–75% accuracy and 0.80–0.84 ROC-AUC** (best single run: 1D CNN, ROC-AUC 0.834). Strong classical ML (Gradient Boosting, 0.838) lands in the same range, which is what you expect on real clinical data.

![ROC curves](results/roc_curves.png)

---

## 1. Project Overview & Clinical Context

In Intensive Care Units (ICUs), continuous monitoring of physiological signals is essential to detect early patient deterioration, and **sepsis** (a life-threatening reaction to infection) is one of the most important cases: every hour of delayed treatment raises mortality.

This project uses **Deep Learning** to predict whether an ICU patient is heading into **sepsis (Critical, y=1)** or will remain **Stable (y=0)** from **24 consecutive hourly readings**.

### What changed from the first (synthetic) version
The first version used a computer-generated dataset and reached ~95% accuracy, because synthetic data is easy to separate. This version uses **real patients**, so the numbers are lower but they are real and defensible. The notebook, step order, models, regularisation and evaluation are the same; only the data and the leakage-safe splitting changed.

### The 9 Monitored Signals (+ 4 flags) per hour (Features):
| Feature | Full Name | Standard Clinical Range | Clinical Relevance |
| :--- | :--- | :--- | :--- |
| **`hr`** | Heart Rate | 60 – 100 bpm | Tachycardia / arrhythmia |
| **`sbp`** | Systolic Blood Pressure | 95 – 135 mmHg | Perfusion and shock |
| **`spo2`** | Blood Oxygen Saturation | 95 – 100 % | Respiratory function |
| **`rr`** | Respiratory Rate | 12 – 20 breaths/min | Earliest sepsis indicator |
| **`temp`** | Body Temperature | 36.5 – 37.3 °C | Fever / hypothermia |
| **`lactate`** | Blood Lactate (log-scaled) | 0.5 – 2.0 mmol/L | Tissue hypoxia, septic shock marker |
| **`wbc`** | White Blood Cell count (log-scaled) | 4 – 11 ×10³/µL | Infection / immune response |
| **`creatinine`** | Serum Creatinine (log-scaled) | 0.6 – 1.3 mg/dL | Kidney dysfunction |
| **`platelets`** | Platelet count (log-scaled) | 150 – 400 ×10³/µL | Clotting problems |
| **`seen_*`** (4 flags) | "Blood test taken yet?" (0/1) | — | Labs are drawn only a few times per stay; the flag separates "not measured yet" from "measured and normal" |

### How the real data becomes the table (`scripts/prepare_dataset.py`)
- **One row = one 24-hour window of one real patient** → 24 hours × 13 channels = 312 numbers + `patient_id` + `label`.
- **Critical (1):** a patient who developed sepsis. The window **ends at the first hour PhysioNet marks as sepsis, which is 6 hours before clinical onset**, plus the next hours still marked as sepsis (up to 6 windows per patient). So this is early warning, not diagnosis after the fact.
- **Stable (0):** a patient who never developed sepsis (3 windows each). The window end-hours are **matched** to the critical patients so "how long the patient has been in ICU" is not a shortcut.
- **Missing values:** last known reading is carried forward (forward fill); anything never measured gets the median. Labs are log-transformed and all channels winsorised at the 0.5/99.5 percentile.
- **Size:** 19,802 windows (9,901 per class) from 5,024 real patients.

---

## 2. Project Directory Structure

```
patient_health_cnn_lstm/
│
├── data/
│   ├── patient_vitals.csv                 ← 19,802 real-patient windows × 314 columns (built from PhysioNet)
│   └── patient_vitals_sample.xlsx         ← Excel preview (sample rows + Data Dictionary)
│
├── notebooks/
│   └── Patient_Health_CNN_LSTM.ipynb      ← Complete pipeline (EDA, split, train, plots, metrics, baselines, ROC)
│
├── models/                                ← Saved trained networks (.keras)
│   ├── cnn_model.keras
│   ├── lstm_model.keras
│   ├── hybrid_cnn_lstm.keras
│   └── transformer_model.keras
│
├── results/                               ← Figures and the real ablation table used in this README
│
├── scripts/
│   ├── prepare_dataset.py                 ← Builds patient_vitals.csv from the raw PhysioNet file
│   └── run_ablation.py                    ← Re-runs the ablation study (3 seeds) → results/ablation.md
│
├── requirements.txt
└── README.md
```

The raw PhysioNet file (`Dataset.csv`, 154 MB) is **not** included; get it from [PhysioNet](https://physionet.org/content/challenge-2019/1.0.0/) or the Kaggle mirror "Prediction of Sepsis" and run `prepare_dataset.py` only if you want to rebuild the CSV. `patient_vitals.csv` already contains the result.

---

## 3. CO3 — Apply (10 Marks): Model Implementation

### Why CNN, LSTM, Hybrid and Transformer (The Core Deep Learning Concepts)

**Why standard Dense networks ignore time:**  
A standard Multilayer Perceptron flattens all 312 numbers (24 × 13) into an unordered vector. It treats Hour 1 and Hour 24 identically. (Honest note from our ablation: on this dataset a regularised MLP is surprisingly competitive, see A1 below, so temporal structure helps less than textbooks suggest.)

### 1D CNN (Conv1D) — Local Temporal Pattern Extractor:
- **How it operates:** A 1D convolutional filter slides along the 24-hour axis. With `kernel_size=3`, it examines local 3-hour windows.
- **What it catches:** Acute localized changes (e.g., a sudden BP drop over 3 hours).
- **Limitation:** Limited receptive field; cannot model long-range 24-hour trends without many pooling layers.

### LSTM (Long Short-Term Memory) — Global Sequential Memory:
- **How it operates:** Recurrent cell with Forget/Input/Output gates and a Cell State passing memory from t=0 to t=23.
- **What it catches:** Gradual deterioration over the whole day.
- **Limitation:** Sensitive to noise; slower; trains on fewer epochs before overfitting here.

### CNN + LSTM Hybrid:
- **How it operates:** `Input (24, 13) → Conv1D (32 filters) → MaxPool1D → LSTM (32 units) → Dense head → ŷ`
- **Idea:** Conv1D extracts local features; LSTM tracks how they evolve. In our results it is **competitive with, not clearly better than**, the single models (differences are within run-to-run noise).

### Transformer (self-attention):
- Processes all 24 hours at once with multi-head attention plus positional embedding. On ~14k training windows it does not beat the simpler models, as expected for small data.

---

### Key Deep Learning Criteria (15-Mark Viva Section)

#### Criterion 1: Bias and Variance in Model Training
- **High Bias (Underfitting):** Training and validation loss both high and flat.
- **High Variance (Overfitting):** Training loss keeps falling while validation loss rises. On real data this happens **early**: validation loss is lowest around epochs 2–7, then rises (see `results/hybrid_training_curves.png`). Without regularisation the hybrid scored only ~68% (A6 below).
- **Balanced Fit:** Dropout + L2 + Early Stopping keep the train/validation gap small enough to reach ~75%.

#### Criterion 2: 3-Way Data Split (Train, Validation, Test), by patient
- **Training Set (70% of patients):** 13,904 windows from 3,516 patients.
- **Validation Set (15%):** 2,948 windows from 754 patients (used by `EarlyStopping`).
- **Test Set (15%):** 2,950 windows from 754 patients, evaluated only once at the end.
- **Why by patient:** one patient gives several overlapping windows. Splitting by row would put the same patient in train and test and inflate accuracy (data leakage). The notebook uses `GroupShuffleSplit` and **asserts** that no patient appears in two sets.

#### Criterion 3: Cross-Validation with scikit-learn (`StratifiedGroupKFold`)
- Demonstrates 5-fold stratified **group** cross-validation (patients never split across folds). A small fast CNN scores **~73% (± ~1.3%)**, consistent with the main test results.
- **Viva Answer (why Train/Val/Test is preferred in Deep Learning):** training neural networks repeatedly is expensive; a single 70/15/15 split on ~20,000 windows is statistically adequate without 5× the compute.

#### Criterion 4: Early Stopping & Stopping Stage
- Callback: `EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)`.
- **Logged Stage (typical run):** training stops around **epochs 8–13**, and Keras restores the weights of the best epoch (about **epochs 2–7**).

#### Criterion 5: Overfitting Prevention (Dropout, L1 vs L2 Regularization)
- **Dropout (0.20–0.30):** randomly zeroes activations, preventing co-adaptation.
- **L2 (λ = 1e-4):** penalises large weights.
- **Why L2 over L1:** all channels interact continuously, so smooth weight decay is preferable to sparse feature selection.
- **Measured effect (ablation A6 → A9):** regularisation + early stopping lifts the hybrid from **68.4% to 74.8%** accuracy and ROC-AUC from 0.748 to 0.822.

#### Criterion 6: Evaluation Metrics & Clinical Imbalance Analysis
- **Accuracy alone is misleading:** a False Negative (missed sepsis) is potentially fatal; a False Positive is an extra check.
- **Recall (Sensitivity):** `TP / (TP + FN)`; **Precision:** `TP / (TP + FP)`; **F1** balances both; **ROC-AUC** measures ranking quality independent of the 0.5 cut-off.

---

### CO3 Performance Summary (unseen test patients, notebook run as shipped)

| Metric | 1D CNN | LSTM | CNN + LSTM Hybrid | Transformer |
| :--- | :---: | :---: | :---: | :---: |
| **Test Accuracy** | 75.4% | 71.1% | 74.4% | 72.8% |
| **Precision** | 71.1% | 65.5% | 70.5% | 69.1% |
| **Recall (Sensitivity)** | 83.3% | 85.1% | 81.3% | 79.4% |
| **F1-Score** | 76.7% | 74.1% | 75.5% | 73.9% |
| **ROC-AUC** | 0.834 | 0.805 | 0.823 | 0.805 |
| **Early Stopping Epoch** | 13 | 8 | 11 | 9 |
| **Optimal Restored Epoch** | 7 | 2 | 5 | 3 |

> **Run-to-run variation:** neural-network training is random, so re-running the notebook changes each number by about **±2 points** (for example the LSTM has scored 71–74% across runs). Treat differences of 1–2 points between models as noise. The 3-seed ablation below is the more stable reference.

![Model comparison](results/model_comparison.png)

---

## 4. CO4 — Comparative Analysis (5 Marks): Baselines on the Same Test Patients

All models below are evaluated on the **same 754 unseen test patients** (2,950 windows). Classical models see the flattened 312 numbers (no time order).

| Model / Method | Type | Accuracy | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: |
| **Logistic Regression** (baseline) | Linear | 72.9% | 73.5% | 0.813 |
| **Random Forest** | Tree ensemble | 75.6% | 73.9% | 0.821 |
| **Gradient Boosting** | Boosted trees | **75.7%** | 75.0% | **0.838** |
| **1D CNN** *(this project)* | Convolutional | 75.4% | **76.7%** | 0.834 |
| **LSTM** *(this project)* | Recurrent | 71.1% | 74.1% | 0.805 |
| **CNN + LSTM Hybrid** *(this project)* | Hybrid CNN-RNN | 74.4% | 75.5% | 0.823 |
| **Transformer** *(this project)* | Attention | 72.8% | 73.9% | 0.805 |

### Analysis (what the numbers actually say)
- **Deep learning vs classical ML:** the best neural networks and Gradient Boosting are within about 1 point of each other. Neural networks give higher **recall** (they catch more sepsis cases, 80–85% vs 71–77% for tree models), while tree models have higher precision. For a screening tool, higher recall is usually preferred.
- **Everything beats a linear model** only modestly (72.9% → ~75%), which shows the signal in 24 hours of routine vitals and labs is real but limited. Sepsis is hard to predict 6 hours ahead.
- **Why not compare to literature accuracies?** Published numbers use different datasets, windows and labels, so they are not comparable with ours. For context: the official Challenge top teams' scores are on a different utility metric.

> **Reference:**  
> Reyna, M. A., et al. (2020). *Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019.* Critical Care Medicine, 48(2).  
> Data licence: CC BY 4.0.

---

## 5. CO5 — Innovation (5 Marks): Ablation Study & Novel Contribution

### Contributions
1. **Leakage-safe real-data pipeline:** matched case/control windows, patient-level split with an explicit no-overlap assertion.
2. **"Lab taken yet?" flags:** a simple feature that tells the network whether a blood test has ever been measured. This single idea moved the hybrid from 72.1% to 74.8% accuracy (F2 → A9).
3. **Dual regularisation (Dropout + L2) with Early Stopping**, with the effect measured by ablation.

### Ablation Study (real results, mean ± std over 3 random seeds, same unseen test patients)

| ID | Experiment | Test Accuracy (%) | F1 (%) | ROC-AUC |
| :-- | :-- | :-: | :-: | :-: |
| A1 | Flat MLP (no time structure), Dropout+L2+ES | 73.8 ± 0.6 | 75.5 | 0.828 ± 0.001 |
| A2 | CNN only, no regularisation, no ES (30 epochs) | 70.9 ± 0.4 | 69.5 | 0.780 ± 0.005 |
| A3 | CNN only, Dropout+L2+ES | 75.0 ± 0.2 | 76.4 | 0.829 ± 0.002 |
| A4 | LSTM only, no regularisation, no ES (30 epochs) | 69.7 ± 1.0 | 67.2 | 0.761 ± 0.006 |
| A5 | LSTM only, Dropout+L2+ES | 73.1 ± 0.1 | 75.0 | 0.813 ± 0.006 |
| A6 | Hybrid, no regularisation, no ES (30 epochs) | 68.4 ± 1.8 | 64.5 | 0.748 ± 0.016 |
| A7 | Hybrid + Dropout only (+ES) | 74.8 ± 0.3 | 76.0 | 0.822 ± 0.003 |
| A8 | Hybrid + L2 only (+ES) | 74.5 ± 0.7 | 75.6 | 0.817 ± 0.000 |
| A9 | Hybrid, Dropout + L2 + ES (full model) | 74.8 ± 0.3 | 75.9 | 0.822 ± 0.003 |
| F1 | Full hybrid, 5 vitals only (no labs) | 69.2 ± 0.1 | 70.3 | 0.752 ± 0.004 |
| F2 | Full hybrid, vitals + 4 labs, no lab-taken flags | 72.1 ± 1.2 | 72.7 | 0.789 ± 0.007 |

(Reproduce with `python scripts/run_ablation.py`, about 10 minutes on CPU.)

### Ablation — Key Findings

| Finding | Evidence |
| :--- | :--- |
| **Regularisation + Early Stopping matter a lot** | Every unregularised model scores 68–71%; the regularised versions 73–75% (e.g. hybrid A6 68.4% → A9 74.8%) |
| **Better inputs matter as much** | Vitals only 69.2% (AUC 0.752) → + labs 72.1% (0.789) → + lab-taken flags 74.8% (0.822) |
| **Architecture matters little here** | Regularised CNN, hybrid and even a flat MLP are within ~1 point (74–75%); LSTM-only is ~2 points lower |
| **Dropout vs L2** | Both help similarly; combining them gives no extra gain beyond Dropout alone (A7 ≈ A9), a legitimate negative result |
| **Honest take-away** | On real clinical data, **data quality and regularisation beat fancy architectures** |

---

## 6. How to Run the Project

### Installation
```bash
pip install -r requirements.txt
```

### Running the Notebook
1. Open `notebooks/Patient_Health_CNN_LSTM.ipynb` in VS Code or JupyterLab (Python 3.10–3.12).
2. Run all cells in order (about 2–3 minutes on a laptop CPU). The notebook trains the four networks, plots loss/accuracy curves, prints classification reports, trains the classical baselines, draws ROC curves and saves the models to `models/`.

### Rebuilding the dataset from the raw PhysioNet file (optional)
```bash
python scripts/prepare_dataset.py --raw path/to/Dataset.csv --out data/patient_vitals.csv
```
Fixed random seed (42) for reproducibility.

---

## 7. Resume / GitHub Summary

> Built an early sepsis warning system on 5,000 real ICU patients (PhysioNet 2019): 24-hour vitals and lab windows, leakage-safe patient-level split, 1D CNN / LSTM / CNN-LSTM / Transformer vs Logistic Regression, Random Forest and Gradient Boosting; ~75% accuracy and 0.83 ROC-AUC on unseen patients, 6 hours before clinical onset.  
> *Python, TensorFlow/Keras, scikit-learn, Pandas, Matplotlib*

**Limitations (say these before an interviewer asks):** one dataset, my own patient-level split (not the official Challenge utility score), balanced case/control sampling (real sepsis prevalence is only a few percent, so precision in deployment would be lower), run-to-run variation of about ±2 points, and not a clinical tool.

---

## 8. Submission Checklist

| Requirement | Status |
| :--- | :---: |
| Source code (Jupyter Notebook) | ✅ |
| Real dataset (CSV + Excel preview) | ✅ |
| Saved Models (.keras) | ✅ |
| requirements.txt | ✅ |
| README with all sections | ✅ |
| CO3 — Model Implementation | ✅ |
| CO4 — Comparative Analysis (real baselines) | ✅ |
| CO5 — Innovation (real ablation study) | ✅ |
| Bias & Variance discussion | ✅ |
| Cross-Validation (StratifiedGroupKFold, 5-Fold) | ✅ |
| Train/Val/Test split (by patient, no leakage) | ✅ |
| Early Stopping | ✅ |
| Dropout regularization | ✅ |
| L1/L2 regularization | ✅ |
| Precision, Recall, F1, Accuracy, ROC-AUC | ✅ |
| Loss vs Epoch plots | ✅ |
