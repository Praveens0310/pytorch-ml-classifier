# Experiments and findings

All numbers are from real runs of the code in this repo
(`python main.py`, seed 42, CPU). Test set: 114 held-out rows.

## Final run

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| PyTorch MLP (32→64→32→2, dropout 0.2) | 98.25% | 98.59% | 98.59% | 98.59% |
| sklearn logistic regression (baseline) | 99.12% | 98.61% | 100% | 99.30% |

- MLP trained 42 epochs before early stopping (patience 10);
  best validation loss 0.0338.
- Confusion matrix (MLP): [[42, 1], [1, 70]] — 1 false positive,
  1 false negative. Baseline: [[42, 1], [0, 71]].

## What was tried

1. **Baseline first.** Logistic regression on the 32 scaled features
   scored 99.12% on the test set. That set the bar: the neural net had
   to justify itself against a one-line model.
2. **MLP architecture.** One hidden layer was enough in principle, but a
   64→32 two-layer net with dropout 0.2 was used to exercise a realistic
   training loop (regularisation, early stopping). It reached 98.25% —
   slightly *below* the baseline.
3. **Engineered features.** Two deterministic features were added
   (`mean_area_per_radius`, `mean_concavity_x_smoothness`). They are
   cheap shape ratios/interactions; on 569 rows their individual effect
   is within noise, so no separate ablation claim is made — they are
   documented as pipeline practice, not as a measured win.
4. **Early stopping.** Without it the model trains the full 60 epochs and
   overfits the small training set (train loss keeps falling while val
   loss stalls). Early stopping on val loss cut the run to 42 epochs.
5. **GenAI demo.** A character-level GRU (hidden 64, 3 epochs) on the
   dataset's own description text (4,794 chars, 73 unique chars):
   loss 2.837 → 1.968 → 1.451. Sampled text is gibberish — expected at
   this scale; the demo exists to show the mechanics (embed → GRU →
   next-character prediction → sampling), not to produce prose.

## What I learned

- On a small, nearly linearly separable dataset, a simple linear model
  beats a neural net. Complexity is not a virtue; the baseline comparison
  is what makes that visible instead of hidden.
- Stratified splits matter: with only 114 test rows, an unstratified
  split could swing the class balance and the metrics with it.
- Fitting the scaler on train only (not the whole dataset) avoids leaking
  test-set statistics into training — a small detail that is easy to get
  wrong.
- Early stopping is doing most of the regularisation work here, more
  than dropout at this scale.
