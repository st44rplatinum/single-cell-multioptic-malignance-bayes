import numpy as np
from scipy.stats import multivariate_normal

np.random.seed(42)

normal = np.random.multivariate_normal(
    mean=[0.20, 0.10, 0.30, 0.25],
    cov=[[0.04, 0.02, 0.02, 0],
         [0.02, 0.03, 0,    0],
         [0.02, 0,    0.04, 0],
         [0,    0,    0,    0.03]],
    size=500
)

malignant = np.random.multivariate_normal(
    mean=[0.75, 0.70, 0.80, 0.75],
    cov=[[0.05, 0.02, 0.02, 0],
         [0.02, 0.06, 0,    0],
         [0.02, 0,    0.05, 0],
         [0,    0,    0,    0.06]],
    size=500
)

mu_norm, std_norm = normal.mean(axis=0), normal.std(axis=0)
mu_mal, std_mal = malignant.mean(axis=0), malignant.std(axis=0)

cov_norm_full = np.cov(normal, rowvar=False)
cov_mal_full = np.cov(malignant, rowvar=False)
mvn_norm = multivariate_normal(mean=mu_norm, cov=cov_norm_full)
mvn_mal = multivariate_normal(mean=mu_mal, cov=cov_mal_full)

def gaussian_pdf(x, mu, sigma):
    return (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))

def naive_posterior(cell, prior_mal=0.5):
    p_norm = np.prod(gaussian_pdf(cell, mu_norm, std_norm))
    p_mal = np.prod(gaussian_pdf(cell, mu_mal, std_mal))
    return (prior_mal * p_mal) / (prior_mal * p_mal + (1 - prior_mal) * p_norm)

def full_posterior(cell, prior_mal=0.5):
    p_norm = mvn_norm.pdf(cell)
    p_mal = mvn_mal.pdf(cell)
    return (prior_mal * p_mal) / (prior_mal * p_mal + (1 - prior_mal) * p_norm)

all_cells = np.vstack([normal, malignant])
naive_scores = np.array([naive_posterior(c) for c in all_cells])
full_scores = np.array([full_posterior(c) for c in all_cells])
diff = naive_scores - full_scores

print("--- 4D batch comparison over", len(all_cells), "cells (RNA-CNV + RNA-ATAC correlated) ---")
print("mean difference (naive - full):", diff.mean())
print("std of difference:", diff.std())
print("fraction where naive is more confident:", (np.abs(naive_scores - 0.5) > np.abs(full_scores - 0.5)).mean())
