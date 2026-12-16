"""
EFA with oblique rotation (oblimin, with promax as a check) on the EFA sample (n = 414).
Produces Supplementary Table 5a (pattern matrix, 31 items) and Supplementary Table 5b (factor correlations).
The varimax comparison (section 6) is reported only in the response to reviewers.
Same approach as the original 'EFA_Main.ipynb' (factor_analyzer, 50/50 split with random_state = 42),
but with an oblique instead of a varimax rotation.
Needs:  pip install pandas numpy openpyxl factor_analyzer "scikit-learn<1.6"
        (factor_analyzer does not work with scikit-learn 1.6 or newer)
Run:    put WhatInfluencedYou.xlsx in the same folder and run  python EFA_oblique_SuppTables5a_5b.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from factor_analyzer import FactorAnalyzer
from factor_analyzer.factor_analyzer import calculate_kmo, calculate_bartlett_sphericity

# ---- 1. Data: validation sample = first 828 responses (by timestamp) ----
raw = pd.read_excel("WhatInfluencedYou.xlsx")
raw = raw.sort_values(raw.columns[0], kind="stable").reset_index(drop=True).iloc[:828]
ITEMS = ['BB_ToU','BB_AcademicReputation','BB_ProgramOffered','BB_CourseCurriculum','BB_CulturalExperience',
         'BB_Facilities_resources','BB_SafetyCampus','BB_DressCode','BB_Infrastructure','BB_FacultyProfile',
         'BB_Discipline','BB_CareerOpportunities','BB_HS','SN_Family','SN_Friends','SN_Seniors','SN_RelativesNeighbors',
         'SN_Teachers','SN_SameBehaviour','Selfesteem','PB_ScholarshipAvailability','PB_UniversityTeamGuidance',
         'PB_LanguageSpoken','PB_AccomodationCostofLiving','PB_SafetyinCampus','PB_UniversitylocatedCity','PB_CourseFee',
         'PB_Ranking','PB_ReputationBrand','PB_AvailabilityofCourse','PB_NearbytoHome']
response_map = {'Very Unimportant': 1, 'Unimportant': 2, 'Neutral': 3, 'Important': 4, 'Very Important': 5,
                'No Influence at all': 1, 'Very little Influence': 2, 'Moderate Influence': 3,
                'Significant Influence': 4, 'Extreme Influence': 5}
df1 = raw.iloc[:, 47:78].copy(); df1.columns = ITEMS
df1 = df1.replace(response_map).astype(float)

# ---- 2. Same split as the original notebook; EFA uses the EFA half only ----
efa_data, cfa_data = train_test_split(df1, test_size=0.5, random_state=42)
print("EFA sample n =", len(efa_data))
kmo_all, kmo_model = calculate_kmo(efa_data)
chi2, p = calculate_bartlett_sphericity(efa_data)
print(f"KMO = {kmo_model:.3f}; Bartlett chi2 = {chi2:.1f}, p = {p:.3g}")

# ---- 3. EFA: 3 factors, minimum residual extraction, oblique rotations ----
FACTOR_NAMES = {"BB": "Behavioural beliefs", "CB": "Control beliefs", "NB": "Normative beliefs"}
def run_efa(data, rotation):
    fa = FactorAnalyzer(n_factors=3, method="minres", rotation=rotation)
    fa.fit(data)
    L = pd.DataFrame(fa.loadings_, index=data.columns)          # pattern matrix (oblique rotation)
    # name factors by their highest-loading items (order of factors can differ between runs)
    names = {}
    for f in L.columns:
        top = L[f].abs().idxmax()
        names[f] = "BB" if top.startswith("BB_") else ("NB" if top.startswith("SN_") else "CB")   # PB_ columns = control-belief items
    order = [k for k in ["BB", "CB", "NB"]]
    L = L.rename(columns=names)
    signs = np.sign(L.sum()); L = L * signs                       # make loadings positive
    k = list(names.values())
    phi = pd.DataFrame(fa.phi_ if rotation != "varimax" else np.eye(3), index=k, columns=k)
    phi = phi.mul(signs, axis=0).mul(signs, axis=1)
    # communality for an oblique solution = diag(P * Phi * P'), P = pattern matrix, Phi = factor correlations
    if rotation == "varimax":
        L["h2"] = (L ** 2).sum(axis=1)
    else:
        L["h2"] = np.diag(L.values @ phi.values @ L.values.T)
        phi = phi
    return L[order + ["h2"]], phi.loc[order, order]

pattern_obl, phi_obl = run_efa(efa_data, "oblimin")
pattern_pro, phi_pro = run_efa(efa_data, "promax")
pattern_var, _ = run_efa(efa_data, "varimax")             # original orthogonal rotation, for comparison
pattern_29, phi_29 = run_efa(efa_data.drop(columns=["SN_SameBehaviour", "Selfesteem"]), "oblimin")

# ---- 4. Supplementary Table 5a: pattern matrix, 31 items ----
def own_and_cross(row):
    vals = row[["BB", "CB", "NB"]].abs()
    return pd.Series({"Highest loading": vals.max(), "Largest cross-loading": vals.drop(vals.idxmax()).max()})
t5a = pattern_obl.round(2)
t5a[["Highest loading", "Largest cross-loading"]] = pattern_obl.apply(own_and_cross, axis=1).round(2)
t5a["Promax: highest loading"] = pattern_pro[["BB", "CB", "NB"]].abs().max(axis=1).round(2)
t5a["Decision"] = np.where((t5a["Highest loading"] < .40) | (t5a["Largest cross-loading"] > .30), "Removed", "Retained")
pd.set_option("display.width", 220)
print("\nSupplementary Table 5a - oblimin pattern matrix (31 items)\n", t5a.to_string())

# ---- 5. Supplementary Table 5b: factor correlations ----
t5b = pd.concat({"Oblimin, 31 items": phi_obl, "Oblimin, final 29 items": phi_29, "Promax, 31 items": phi_pro}).round(2)
print("\nSupplementary Table 5b - factor correlations\n", t5b)

# ---- 6. Comparison with the original varimax rotation ----
def n_cross(L, cut=.30):
    v = L[["BB", "CB", "NB"]].abs()
    return int((v.apply(lambda r: r.drop(r.idxmax()).max(), axis=1) > cut).sum())
print(f"\nItems with a cross-loading > .30: varimax {n_cross(pattern_var)} of 31; oblimin {n_cross(pattern_obl)} of 31")

# ---- 7. Final 29-item solution summary ----
f = pattern_29[["BB", "CB", "NB"]].abs()
print(f"\nFinal 29 items: own loadings {f.max(axis=1).min():.2f}-{f.max(axis=1).max():.2f}; "
      f"largest cross-loading {f.apply(lambda r: r.drop(r.idxmax()).max(), axis=1).max():.2f}")

with pd.ExcelWriter("Supplementary_Tables_5a_5b_EFA_oblique.xlsx") as xw:
    t5a.to_excel(xw, sheet_name="5a Pattern matrix (oblimin)")
    t5b.to_excel(xw, sheet_name="5b Factor correlations")
    pattern_29.round(2).to_excel(xw, sheet_name="Final 29 items (oblimin)")
print("\nSaved Supplementary_Tables_5a_5b_EFA_oblique.xlsx")
