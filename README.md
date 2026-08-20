# Bayesian Evidence Fusion for Malignant Cell-State Classification

A naive Bayes prototype for single-cell state classification in computational oncology, built up in
stages: a two-feature baseline, a direct test of what happens when the naive independence assumption
is deliberately violated, an extension to four features, and a repeat of that same independence test
at four dimensions.

All data is simulated (Gaussian per class) rather than drawn from real sequencing data — the focus is
on the probabilistic mechanics and on testing the naive Bayes independence assumption directly, not on
a specific dataset.

## Motivation

Two of the four simulated features are RNA malignancy score and CNV burden. A standard naive Bayes
model assumes features are conditionally independent given the class. Biologically this is unlikely to
be exactly true — higher CNV burden can directly drive higher RNA malignancy scores through a
gene-dosage effect — so this project tests, rather than assumes, how much that simplification costs.

## Project structure

| File | Stage |
|---|---|
| `01_naive_bayes_2d_baseline.py` | Two-feature (RNA, CNV) naive Bayes, independent by construction |
| `02_naive_bayes_2d_correlated.py` | Same two features, correlation reintroduced; naive vs. full-covariance model compared over 1000 cells |
| `03_naive_bayes_4d_baseline.py` | Extended to four features (+ ATAC, protein), independent by construction; validated against a full 4D Gaussian |
| `04_naive_bayes_4d_correlated.py` | Four features with two realistic correlations (RNA–CNV, RNA–ATAC) reintroduced; naive vs. full compared over 1000 cells |
| `figures/` | Generated plots (scatter of simulated classes, naive-vs-full posterior comparison) |

## Method

For a cell with evidence X, the model estimates:

```
P(Malignant | X) = P(X | Malignant) · P(Malignant) / P(X)
```

The naive model factorises `P(X | Malignant)` as the product of independent per-feature likelihoods.
The "full" model, used only as a comparison baseline in scripts 02 and 04, instead uses the actual
fitted covariance matrix via a multivariate Gaussian, so it correctly accounts for correlation between
features. Comparing the two isolates exactly what the independence assumption costs.

## Key results

**Two-feature baseline** — the two classes are separable but overlapping (see `figures/scatter_normal_vs_malignant.png`); a test cell (0.60, 0.55) is classified malignant with posterior 0.989.

**Independence assumption tested (2D, correlated)** — with a positive correlation reintroduced (ρ ≈ 0.56 normal / 0.30 malignant), the naive model is more confident than the full model — further from 0.5 — in **94% of 1000 simulated cells** (mean signed difference 0.005, std 0.048). See `figures/scatter_correlated.png` and `figures/scatter_naive_vs_full.png`.

**Four-feature consistency check** — with covariance diagonal by construction, the naive product and a full 4D multivariate Gaussian agree to within ~0.0002, confirming the four-feature extension is implemented correctly.

**Independence assumption tested (4D, correlated)** — with two of six feature pairs correlated (RNA–CNV, RNA–ATAC), naive overconfidence drops to **87% of cells** (mean difference 0.004, std 0.055) — less frequent than the 2D case, likely because the two remaining uncorrelated features dilute the effect of the two mishandled pairs, even though the typical size of disagreement (std) increases slightly.

| Statistic | 2D (1 of 1 pairs correlated) | 4D (2 of 6 pairs correlated) |
|---|---|---|
| Mean difference (naive − full) | 0.0046 | 0.0038 |
| Std of difference | 0.0483 | 0.0547 |
| Fraction where naive is more confident | 0.94 | 0.87 |

## Limitations and next steps

- Only 2 of 6 possible feature pairs were tested with real correlation at four dimensions.
- No missing-data handling yet — real single-cell multi-omic data rarely has every feature measured for every cell.
- No calibration check against ground truth yet; the analysis so far compares two models against each other, not either model against real labels.
- All evidence is simulated; the natural next step is real single-cell data with known malignant/normal labels (e.g. inferCNV-derived CNV scores and a marker-gene expression score).

## Running it

```bash
pip install -r requirements.txt
python 01_naive_bayes_2d_baseline.py
python 02_naive_bayes_2d_correlated.py
python 03_naive_bayes_4d_baseline.py
python 04_naive_bayes_4d_correlated.py
```

All four scripts set `np.random.seed(42)`, so results are reproducible run to run.
