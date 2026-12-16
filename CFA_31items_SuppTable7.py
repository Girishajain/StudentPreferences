"""
Supplementary Table 7: CFA of all 31 items with Self-esteem under Control Beliefs (CB),
its intended domain, and Same Behaviour under Normative Beliefs (NB). CFA sample (n = 414).
Same approach as the original 'CFA Main.ipynb' (semopy), with the 50/50 split (random_state = 42).
Needs: pip install pandas numpy scikit-learn semopy openpyxl
Run:   put WhatInfluencedYou.xlsx in the same folder and run  python CFA_31items_SuppTable7.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import semopy
from semopy import Model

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

# ---- 2. Same split as the original notebook ----
efa_data, cfa_data = train_test_split(df1, test_size=0.5, random_state=42)
print("CFA sample n =", len(cfa_data))

# ---- 3. Models ----
BB  = ITEMS[0:13]
NB  = ['SN_Family','SN_Friends','SN_Seniors','SN_RelativesNeighbors','SN_Teachers']
CB = ITEMS[20:31]    # control-belief items (column names keep the original PB_ prefix)
def spec(nb, cb):
    return (f"Behavioural_Beliefs =~ {' + '.join(BB)}\n"
            f"Normative_Beliefs =~ {' + '.join(nb)}\n"
            f"Control_Beliefs =~ {' + '.join(cb)}")

models = {
    "31 items (Self-esteem under CB)": spec(NB + ['SN_SameBehaviour'], CB + ['Selfesteem']),   # corrected placement
    "31 items (Same Behaviour also under CB)": spec(NB, CB + ['Selfesteem', 'SN_SameBehaviour']),
    "29 items (final model)": spec(NB, CB),
}

def fit(desc):
    m = Model(desc); m.fit(cfa_data, obj="MLW")              # maximum likelihood
    est = m.inspect(std_est=True)
    load = est[est["op"] == "~"].rename(columns={"lval": "Item", "rval": "Factor", "Est. Std": "Std loading"})
    load = load[["Factor", "Item", "Std loading", "Std. Err", "p-value"]].copy()
    load["R2"] = load["Std loading"] ** 2
    stats = semopy.calc_stats(m).T
    return load, stats

results, fits = {}, {}
for name, desc in models.items():
    results[name], s = fit(desc)
    fits[name] = s.loc[["chi2", "DoF", "CFI", "TLI", "RMSEA"], "Value"]

# ---- 4. Supplementary Table 7 (31-item model, Self-esteem under CB) ----
t7 = results["31 items (Self-esteem under CB)"].copy()
final = results["29 items (final model)"].set_index("Item")["Std loading"]
t7["Std loading (final 29-item model)"] = t7["Item"].map(final)
t7["Status"] = np.where(t7["Item"].isin(final.index), "Retained", "Removed (EFA)")
pd.set_option("display.width", 200)
print(t7.round(3).to_string(index=False))

alt = results["31 items (Same Behaviour also under CB)"]
print("\nSame Behaviour loading when placed under CB:",
      round(float(alt.loc[alt["Item"] == "SN_SameBehaviour", "Std loading"].iloc[0]), 3))
fit_table = pd.DataFrame(fits).T.astype(float).round(3)
print("\nModel fit (ML):\n", fit_table)
# Note: semopy reports CFI/TLI/RMSEA but not SRMR or RMSEA confidence intervals; these come from lavaan (R).

with pd.ExcelWriter("Supplementary_Table_7_CFA_31items.xlsx") as xw:
    t7.round(3).to_excel(xw, sheet_name="Supp Table 7", index=False)
    fit_table.to_excel(xw, sheet_name="Model fit")
print("\nSaved Supplementary_Table_7_CFA_31items.xlsx")
