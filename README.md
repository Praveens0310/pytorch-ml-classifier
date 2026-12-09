# PyTorch ML Classifier

A hands-on PyTorch machine-learning project: a neural-network classifier
(MLP) on the real **Breast Cancer Wisconsin (Diagnostic)** dataset, with a
pandas data pipeline, train/validation/test evaluation, a scikit-learn
baseline for comparison, a pytest suite, and a small character-level
language-model demo. CPU only, no GPU, no cloud.

Built to close a PyTorch skill gap for a job application
(YellowSense Technologies — AI ML Intern). Every number below comes from an
actual run of the code in this repo; nothing is invented.

## Dataset

Breast Cancer Wisconsin (Diagnostic), loaded with
`sklearn.datasets.load_breast_cancer` — **569 rows, 30 numeric features**
computed from digitised fine-needle-aspirate images, target 0 = malignant,
1 = benign (212 malignant / 357 benign). Source: W. H. Wolberg et al.,
University of Wisconsin Hospitals, Madison. No synthetic or invented rows.

## What the project does

- **Data pipeline** (`src/data.py`) — pandas load, duplicate/missing-value
  checks (0 missing, 0 duplicates — verified, not assumed), 2 engineered
  features (`mean_area_per_radius`, `mean_concavity_x_smoothness`),
  stratified 60/20/20 train/validation/test split
  (341 / 114 / 114), `StandardScaler` fitted on train only.
- **PyTorch model** (`src/model.py`) — MLP 32 → 64 → 32 → 2, ReLU,
  dropout 0.2, Adam (lr 1e-3, weight decay 1e-4), cross-entropy loss,
  early stopping (patience 10) on validation loss. CPU only.
- **Baseline** (`src/evaluate.py`) — scikit-learn logistic regression on
  the same scaled features, so the neural net has something to beat.
- **GenAI demo** (`src/genai_demo.py`) — a small character-level GRU
  trained on the dataset's own description text (4,794 chars). A learning
  demo of next-character prediction, not a production LLM; its sampled
  output is gibberish, as expected at this scale.

## Results (real run, `results/metrics.json`)

| Model | Test accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **PyTorch MLP** | **98.25%** (112/114) | 98.59% | 98.59% | 98.59% |
| sklearn logistic regression (baseline) | 99.12% (113/114) | 98.61% | 100% | 99.30% |

Confusion matrix (MLP, test set): [[42, 1], [1, 70]] — one false
positive, one false negative. Trained 42 epochs (early stopping),
best validation loss 0.0338.

Honest finding: on this small, nearly linearly separable dataset the
logistic-regression baseline slightly beats the MLP (99.12% vs 98.25%).
The MLP is still the point of the project — it demonstrates the PyTorch
training loop — but the baseline shows the extra complexity buys nothing
here. See `EXPERIMENTS.md` for what was tried and why.

GenAI demo: character-level GRU, 3 epochs, loss 2.837 → 1.968 → 1.451.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # CPU-only PyTorch
python main.py                    # trains, evaluates, writes results/metrics.json
python -m pytest tests/ -q        # 9 tests
python src/genai_demo.py          # small character-level LM demo
```

## Tests

`python -m pytest tests/ -q` — **9 passed**. Covers data loading/cleaning,
feature engineering, split sizes and scaling, model forward shape, training
on a tiny subset, metric computation against hand-checked values, baseline
sanity (>90% accuracy), and save/load round-trip (predictions identical
after reload).

## Project structure

```
src/data.py        pandas load / clean / feature engineering / split
src/model.py       PyTorch MLP + training loop (early stopping)
src/evaluate.py    accuracy / precision / recall / F1 + sklearn baseline
src/genai_demo.py  tiny character-level GRU demo
main.py            end-to-end run, writes results/metrics.json
tests/             pytest suite (9 tests)
results/           metrics.json from the real run
EXPERIMENTS.md     what was tried, what worked, numbers
WORKFLOW.md        how the repo was developed (branches + PRs, solo)
```

## Limitations

- Solo project; no team, no code review by anyone else — branches and PRs
  were used as a self-review mechanism (see `WORKFLOW.md`).
- Small dataset (569 rows); results would not generalise to a clinical
  setting and this is not a medical tool.
- CPU-only training; a few dozen epochs on a tiny dataset.
- The GenAI demo is a toy-scale character model, not a usable language model.
- No TensorFlow is used anywhere in this project; PyTorch only.
