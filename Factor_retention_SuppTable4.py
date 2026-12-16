"""
Supplementary Table 4: number of factors to retain (EFA sample, n = 414, 31 items)
  1. Parallel analysis (Horn, 1965): observed eigenvalues are compared with the mean eigenvalues
     of 500 random datasets of the same size; factors are retained while observed > random.
  2. Optimal coordinates (Raiche et al., 2013): a non-graphical scree test. Each eigenvalue is compared
     with the value predicted by a straight line through the next eigenvalue and the last eigenvalue;
     factors are retained while observed > predicted (and observed > random eigenvalue).
Run: put sample_828.csv in the same folder and run  python Factor_retention_SuppTable4.py
Needs: pip install numpy pandas openpyxl
"""
import numpy as np
import pandas as pd

# ---- data: EFA half of the validation sample ----
d = pd.read_csv("sample_828.csv")
ITEMS = [c for c in d.columns if c.startswith(("BB_", "SN_", "PB_")) or c == "Selfesteem"]   # 31 items
X = d.loc[d["split"] == "EFA", ITEMS].to_numpy(float)
n, p = X.shape
print(f"EFA sample: n = {n}, items = {p}")

# ---- observed eigenvalues of the correlation matrix ----
observed = np.sort(np.linalg.eigvalsh(np.corrcoef(X, rowvar=False)))[::-1]

# ---- 1. Parallel analysis: 500 random normal datasets of the same size ----
rng = np.random.default_rng(42)
random_eigs = np.array([np.sort(np.linalg.eigvalsh(np.corrcoef(rng.standard_normal((n, p)), rowvar=False)))[::-1]
                        for _ in range(500)])
random_mean = random_eigs.mean(axis=0)
pa_retain = observed > random_mean
n_pa = int(np.argmin(pa_retain))                     # number of factors before the first "no"

# ---- 2. Optimal coordinates ----
predicted = np.full(p, np.nan)
for i in range(p - 2):
    slope = (observed[-1] - observed[i + 1]) / (p - (i + 2))   # line through eigenvalue i+2 and the last eigenvalue
    predicted[i] = observed[i + 1] - slope                       # value of that line at position i+1
oc_retain = (observed > predicted) & pa_retain
n_oc = int(np.argmin(oc_retain))

# ---- Supplementary Table 4 (first 10 factors) ----
K = 10
table = pd.DataFrame({
    "Factor": range(1, K + 1),
    "Observed eigenvalue": observed[:K].round(2),
    "Random eigenvalue (mean of 500)": random_mean[:K].round(2),
    "Retain (parallel analysis)": np.where(np.arange(K) < n_pa, "Yes", "No"),
    "Predicted eigenvalue (optimal coordinates)": predicted[:K].round(2),
    "Retain (optimal coordinates)": np.where(np.arange(K) < n_oc, "Yes", "No"),
})
print(table.to_string(index=False))
print(f"\nParallel analysis: {n_pa} factors | Optimal coordinates: {n_oc} factors")
table.to_excel("Supplementary_Table_4_factor_retention.xlsx", index=False)
print("Saved Supplementary_Table_4_factor_retention.xlsx")
