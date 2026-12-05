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

Mean ± std over 3 random seeds; same unseen test patients as the notebook.
