import numpy as np
import scipy.stats as stats

np.random.seed(42)

# Feature 1 = RNA malignancy score
# Feature 2 = CNV burden

normal = np.random.multivariate_normal(
    mean=[0.2, 0.1],
    cov=[[0.04, 0.02],
         [0.02, 0.03]],
    size=500
)

malignant = np.random.multivariate_normal(
    mean=[0.75, 0.70],
    cov=[[0.05, 0.02],
         [0.02, 0.06]],
    size=500
)

corr_norm = np.corrcoef(normal[:, 0], normal[:, 1])[0, 1]
corr_mal = np.corrcoef(malignant[:, 0], malignant[:, 1])[0, 1]

print("Normal correlation:", corr_norm)
print("Malignant correlation:", corr_mal)

mean_A_norm, std_A_norm = normal[:, 0].mean(), normal[:, 0].std()
mean_B_norm, std_B_norm = normal[:, 1].mean(), normal[:, 1].std()

mean_A_mal, std_A_mal = malignant[:, 0].mean(), malignant[:, 0].std()
mean_B_mal, std_B_mal = malignant[:, 1].mean(), malignant[:, 1].std()

cov_norm_full = np.cov(normal, rowvar=False)
cov_mal_full = np.cov(malignant, rowvar=False)

mvn_norm = stats.multivariate_normal(mean=[mean_A_norm, mean_B_norm], cov=cov_norm_full)
mvn_mal = stats.multivariate_normal(mean=[mean_A_mal, mean_B_mal], cov=cov_mal_full)

def naive_posterior(point, prior_mal=0.5):
    p_norm = (
        stats.norm.pdf(point[0], mean_A_norm, std_A_norm)
        * stats.norm.pdf(point[1], mean_B_norm, std_B_norm)
    )
    p_mal = (
        stats.norm.pdf(point[0], mean_A_mal, std_A_mal)
        * stats.norm.pdf(point[1], mean_B_mal, std_B_mal)
    )
    return (prior_mal * p_mal) / (prior_mal * p_mal + (1 - prior_mal) * p_norm)

def full_posterior(point, prior_mal=0.5):
    p_norm = mvn_norm.pdf(point)
    p_mal = mvn_mal.pdf(point)
    return (prior_mal * p_mal) / (prior_mal * p_mal + (1 - prior_mal) * p_norm)

test_cell = np.array([0.60, 0.55])

print("naive:", naive_posterior(test_cell))
print("full: ", full_posterior(test_cell))

all_cells = np.vstack([normal, malignant])

naive_scores = np.array([naive_posterior(cell) for cell in all_cells])
full_scores = np.array([full_posterior(cell) for cell in all_cells])

diff = naive_scores - full_scores

print("\n--- Batch comparison over", len(all_cells), "cells ---")
print("mean difference (naive - full):", diff.mean())
print("std of difference:", diff.std())
print(
    "fraction where naive is more confident (further from 0.5):",
    (np.abs(naive_scores - 0.5) > np.abs(full_scores - 0.5)).mean()
)
