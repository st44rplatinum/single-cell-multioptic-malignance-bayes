import matplotlib.pyplot as plt
import numpy as np

np.random.seed(42)

# Feature 1 = RNA malignancy score
# Feature 2 = CNV burden

normal = np.random.multivariate_normal(
    mean=[0.2, 0.1],
    cov=[[0.04, 0],
         [0, 0.03]],
    size=500
)

malignant = np.random.multivariate_normal(
    mean=[0.75, 0.70],
    cov=[[0.05, 0],
         [0, 0.06]],
    size=500
)

print(normal.shape)
print(malignant.shape)

# normal class
mean_A_norm, std_A_norm = normal[:, 0].mean(), normal[:, 0].std()
mean_B_norm, std_B_norm = normal[:, 1].mean(), normal[:, 1].std()

# malignant class
mean_A_mal, std_A_mal = malignant[:, 0].mean(), malignant[:, 0].std()
mean_B_mal, std_B_mal = malignant[:, 1].mean(), malignant[:, 1].std()

print(mean_A_norm, std_A_norm)
print(mean_A_mal, std_A_mal)

cov_norm = np.cov(normal, rowvar=False)
cov_mal = np.cov(malignant, rowvar=False)

plt.figure(figsize=(8, 6))

plt.scatter(
    normal[:, 0],
    normal[:, 1],
    alpha=0.5,
    label="Normal"
)

plt.scatter(
    malignant[:, 0],
    malignant[:, 1],
    alpha=0.5,
    label="Malignant"
)

plt.xlabel("RNA malignancy score")
plt.ylabel("CNV burden score")
plt.title("Normal vs Malignant cells")
plt.legend()
plt.savefig("figures/scatter_normal_vs_malignant.png", dpi=150)
plt.show()

new_cell = np.array([0.60, 0.55])

# Parameters estimated from our simulated data

# Normal
mu_norm = np.array([mean_A_norm, mean_B_norm])
std_norm = np.array([std_A_norm, std_B_norm])

# Malignant
mu_mal = np.array([mean_A_mal, mean_B_mal])
std_mal = np.array([std_A_mal, std_B_mal])

def gaussian_pdf(x, mean, std):
    return (
        1 / (std * np.sqrt(2 * np.pi))
        * np.exp(-0.5 * ((x - mean) / std)**2)
    )

# Normal likelihoods
p_RNA_given_norm = gaussian_pdf(
    new_cell[0],
    mu_norm[0],
    std_norm[0]
)

p_CNV_given_norm = gaussian_pdf(
    new_cell[1],
    mu_norm[1],
    std_norm[1]
)

# Malignant likelihoods
p_RNA_given_mal = gaussian_pdf(
    new_cell[0],
    mu_mal[0],
    std_mal[0]
)

p_CNV_given_mal = gaussian_pdf(
    new_cell[1],
    mu_mal[1],
    std_mal[1]
)

p_X_given_norm = p_RNA_given_norm * p_CNV_given_norm

p_X_given_mal = p_RNA_given_mal * p_CNV_given_mal

print("P(RNA | Normal):", p_RNA_given_norm)
print("P(CNV | Normal):", p_CNV_given_norm)

print("P(RNA | Malignant):", p_RNA_given_mal)
print("P(CNV | Malignant):", p_CNV_given_mal)

print("P(X | Normal):", p_X_given_norm)
print("P(X | Malignant):", p_X_given_mal)

prior_norm = 0.5
prior_mal = 0.5

posterior_mal = (
    prior_mal * p_X_given_mal
) / (
    prior_mal * p_X_given_mal
    + prior_norm * p_X_given_norm
)

posterior_norm = (
    prior_norm * p_X_given_norm
) / (
    prior_mal * p_X_given_mal
    + prior_norm * p_X_given_norm
)

print("P(Malignant | X):", posterior_mal)
print("P(Normal | X):", posterior_norm)

if posterior_mal > posterior_norm:
    print("The cell is classified as MALIGNANT")
else:
    print("The cell is classified as NORMAL")
