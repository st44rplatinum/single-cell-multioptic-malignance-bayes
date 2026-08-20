import numpy as np
from scipy.stats import multivariate_normal

np.random.seed(42)

normal = np.random.multivariate_normal(
    mean=[0.20, 0.10, 0.30, 0.25],
    cov=[
        [0.04, 0,    0,    0],
        [0,    0.03, 0,    0],
        [0,    0,    0.04, 0],
        [0,    0,    0,    0.03]
    ],
    size=500
)

malignant = np.random.multivariate_normal(
    mean=[0.75, 0.70, 0.80, 0.75],
    cov=[
        [0.05, 0,    0,    0],
        [0,    0.06, 0,    0],
        [0,    0,    0.05, 0],
        [0,    0,    0,    0.06]
    ],
    size=500
)

mu_norm = normal.mean(axis=0)
std_norm = normal.std(axis=0)

mu_mal = malignant.mean(axis=0)
std_mal = malignant.std(axis=0)

print("Normal means:", mu_norm)
print("Normal SDs:", std_norm)

print("Malignant means:", mu_mal)
print("Malignant SDs:", std_mal)

new_cell = np.array([0.60, 0.55, 0.65, 0.60])

def gaussian_pdf(x, mu, sigma):
    return (
        1 / (sigma * np.sqrt(2 * np.pi))
        * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))
    )

p_features_given_norm = gaussian_pdf(
    new_cell,
    mu_norm,
    std_norm
)

p_features_given_mal = gaussian_pdf(
    new_cell,
    mu_mal,
    std_mal
)

print("Individual likelihoods - Normal:",
      p_features_given_norm)

print("Individual likelihoods - Malignant:",
      p_features_given_mal)

p_X_given_norm = np.prod(p_features_given_norm)
p_X_given_mal = np.prod(p_features_given_mal)

print("P(X | Normal):", p_X_given_norm)
print("P(X | Malignant):", p_X_given_mal)

prior_norm = 0.5
prior_mal = 0.5

denominator = (
    prior_mal * p_X_given_mal
    + prior_norm * p_X_given_norm
)

posterior_mal = (
    prior_mal * p_X_given_mal
) / denominator

posterior_norm = (
    prior_norm * p_X_given_norm
) / denominator

print("P(Malignant | X):", posterior_mal)
print("P(Normal | X):", posterior_norm)

if posterior_mal > posterior_norm:
    print("Classification: Malignant")
else:
    print("Classification: Normal")

# Consistency check: does the naive product agree with a full 4D
# multivariate Gaussian, given the covariance here is diagonal?
cov_norm_4d = np.cov(normal, rowvar=False)
cov_mal_4d = np.cov(malignant, rowvar=False)

mvn_norm_4d = multivariate_normal(mean=mu_norm, cov=cov_norm_4d)
mvn_mal_4d = multivariate_normal(mean=mu_mal, cov=cov_mal_4d)

p_X_given_norm_full = mvn_norm_4d.pdf(new_cell)
p_X_given_mal_full = mvn_mal_4d.pdf(new_cell)

posterior_mal_full = (
    prior_mal * p_X_given_mal_full
) / (
    prior_mal * p_X_given_mal_full + prior_norm * p_X_given_norm_full
)

print("\n--- 4D consistency check ---")
print("naive posterior (product of 4):", posterior_mal)
print("full posterior (4D multivariate):", posterior_mal_full)
