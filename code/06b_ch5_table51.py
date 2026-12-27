"""
06b_ch5_table51.py
==================
Table 5.1 (Chapter 5): individual-level predictors of AGP, WVS Wave 7 v6.0,
on the measures Chapter 3 describes.

  Emancipative values   RESEMAVAL (Welzel's four-domain index, 0-1)
  Institutional trust   Q71 government, Q72 political parties, Q73 parliament
                        (reversed; mean of available items, at least two of three)
  Economic insecurity   Q50 satisfaction with the household's finances (reversed).
                        The first edition also described income-security and income-adequacy
                        items, but Wave 7 has none (its Q46 and Q47 are happiness and health).
                        The insecurity result depends on the item: see ch5_wave7_sensitivity.csv.
  Controls              age (Q262), education (Q275R, three categories), sex (Q260),
                        household income (Q288R, else Q288), urban residence (H_URBRURAL)

OLS with country fixed effects, W_WEIGHT, SEs clustered by country. Continuous
predictors standardized within country.

Produces results/tables/ch5_wave7_final.csv        Table 5.1
         results/tables/ch5_wave7_sensitivity.csv  Model 1 under other measures, including
                                                   the ones used for the 2026 printing
         results/tables/ch5_wave7_descriptives.csv Section 5.2 figures

Author: Darin R. Molnar
"""
import os, sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RAW, TABLES

FILE = os.path.join(RAW, "wvs_wave7", "WVS_Cross-National_Wave_7_csv_v6_0.csv")
TRUST7 = ["Q64", "Q65", "Q69", "Q70", "Q71", "Q72", "Q73"]
ITEMS = ["Q46", "Q47", "Q50", "Q51", "Q53", "Q54", "Q142", *TRUST7, "Q235", "Q237", "Q238",
         "Q260", "Q262", "Q275R", "Q288", "H_URBRURAL", "Y002", "RESEMAVAL", "W_WEIGHT"]


def load():
    d = pd.read_csv(FILE, usecols=ITEMS + ["B_COUNTRY_ALPHA"], low_memory=False)
    for c in ITEMS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
        d[c] = d[c].where(d[c] >= 0)
    d["country"] = d.B_COUNTRY_ALPHA
    d["leader"], d["army"], d["nodem"] = 5 - d.Q235, 5 - d.Q237, d.Q238
    d["agp"] = d[["leader", "army", "nodem"]].mean(axis=1, skipna=False)

    def z(s):
        g = s.groupby(d.country)
        return (s - g.transform("mean")) / g.transform("std").replace(0, np.nan)

    def index(cols, need):
        m = pd.concat(cols, axis=1)
        return m.mean(axis=1).where(m.notna().sum(axis=1) >= need)

    d["emancipative"], d["postmat"] = z(d.RESEMAVAL), z(d.Y002)
    d["trust_raw"] = index([5 - d[c] for c in ["Q71", "Q72", "Q73"]], 2)
    d["inst_trust"] = z(d.trust_raw)
    d["trust_courts"] = z(index([5 - d[c] for c in ["Q70", "Q71", "Q72", "Q73"]], 2))
    d["trust7"] = z(index([5 - d[c] for c in TRUST7], 1))
    # every insecurity item: high = insecure
    fin, cash, job = -d.Q50, -d.Q54, -d.Q142
    d["insecurity_raw"], d["insecurity"] = (10 - d.Q50) / 9, z(fin)
    d["ins_cash"], d["ins_job"] = z(cash), z(job)
    d["ins_three"] = z(index([z(fin), z(cash), z(job)], 2))
    d["ins_deprivation"] = z(index([z(-d[c]) for c in ["Q51", "Q53", "Q54"]], 2))
    d["ins_q46_47_50"] = z(index([z(d.Q46), z(d.Q47), z(fin)], 2))
    d["ins_lowincome"] = z(-d.Q288)
    d["male"] = (d.Q260 == 1).astype(float).where(d.Q260.notna())
    d["age"], d["edu"], d["income"] = z(d.Q262), z(d.Q275R), z(d.Q288)
    d["age_pooled"] = (d.Q262 - d.Q262.mean()) / d.Q262.std()
    d["urban"] = (d.H_URBRURAL == 1).astype(float).where(d.H_URBRURAL.notna())
    d["insec_x_emancip"] = d.insecurity * d.emancipative
    return d


def fit(d, y, xs, weighted=True):
    """Within-country OLS; CR1 standard errors clustered by country."""
    f = d[[y, *xs, "W_WEIGHT", "country"]].dropna()
    w, g = f.W_WEIGHT if weighted else f.W_WEIGHT * 0 + 1, f.country
    v = f[[y, *xs]]
    for c in xs:
        assert v[c].std() > 0, f"{c} is constant"
    mean = v.mul(w, axis=0).groupby(g).transform("sum").div(w.groupby(g).transform("sum"), axis=0)
    r = v - mean
    X, Y, W = r[xs].to_numpy(), r[y].to_numpy(), w.to_numpy()
    A = np.linalg.inv(X.T @ (X * W[:, None]))
    b = A @ (X.T @ (W * Y))
    e = Y - X @ b
    S = pd.DataFrame(X * (W * e)[:, None]).groupby(g.to_numpy()).sum().to_numpy()
    n, G, k = len(f), g.nunique(), len(xs) + g.nunique()
    se = np.sqrt(np.diag(A @ (S.T @ S) @ A) * G / (G - 1) * (n - 1) / (n - k))
    ybar = np.average(v[y], weights=W)
    r2 = 1 - (W * e**2).sum() / (W * (v[y] - ybar) ** 2).sum()
    out = pd.DataFrame({"predictor": xs, "coef": b, "se": se, "pval": 2 * stats.norm.sf(abs(b / se))})
    return out.assign(n=n, countries=G, r2=r2, y_mean=ybar,
                      y_sd=np.sqrt(np.average((v[y] - ybar) ** 2, weights=W)))


def main():
    d = load()
    demo = ["age", "edu", "income", "male", "urban"]
    core = ["emancipative", "insecurity", "inst_trust"]
    spec = {"M1_main": ("agp", core + demo), "M2_interact": ("agp", core + ["insec_x_emancip"] + demo),
            "M3_leader": ("leader", core + demo), "M4_army": ("army", core + demo),
            "M5_nodem": ("nodem", core + demo)}
    t = pd.concat([fit(d, y, xs).assign(model=m) for m, (y, xs) in spec.items()])
    t = t[["model", "predictor", "coef", "se", "pval", "n", "countries", "r2", "y_mean", "y_sd"]]
    t.to_csv(os.path.join(TABLES, "ch5_wave7_final.csv"), index=False, float_format="%.6g")

    old = ["postmat", "ins_lowincome", "trust7", "male", "age_pooled", "edu"]
    printed = fit(d, "agp", old, weighted=False)
    # self-check: the measures used for the 2026 printing must still give its Table 5.1, Model 1
    # (run without survey weights, with age standardized over the pooled sample)
    assert printed.n.iloc[0] == 79479 and np.allclose(printed.coef, [-.030, -.006, .035, -.026, -.068, -.083], atol=.002), printed
    alt = {"2026 printing's measures, weighted": old, "As Table 5.1": core + demo}
    for name, col in {"finances, cash income, job worry (Q50, Q54, Q142)": "ins_three", "gone without cash income only (Q54)": "ins_cash",
                      "job worry only (Q142)": "ins_job", "deprivation: food, medicine, cash (Q51, Q53, Q54)": "ins_deprivation",
                      "happiness, health, finances (Q46, Q47, Q50)": "ins_q46_47_50"}.items():
        alt["Insecurity: " + name] = ["emancipative", col, "inst_trust"] + demo
    alt["Insecurity: low income, no separate income term"] = ["emancipative", "ins_lowincome", "inst_trust", "age", "edu", "male", "urban"]
    alt["Trust: adding courts (Q70)"] = ["emancipative", "insecurity", "trust_courts"] + demo
    alt["No income or urban controls"] = core + ["age", "edu", "male"]
    alt["Insecurity without emancipative values or trust"] = ["insecurity"] + demo
    s = pd.concat([printed.assign(spec="2026 printing (postmaterialism, low income, seven institutions, unweighted)"),
                   fit(d, "agp", core + demo, weighted=False).assign(spec="As Table 5.1, unweighted"),
                   *[fit(d, "agp", xs).assign(spec=k) for k, xs in alt.items()]])
    s[["spec", "predictor", "coef", "se", "pval", "n", "countries", "r2"]].to_csv(
        os.path.join(TABLES, "ch5_wave7_sensitivity.csv"), index=False, float_format="%.6g")

    f = d[["agp", *core, *demo, "W_WEIGHT", "country", "trust_raw", "insecurity_raw", "RESEMAVAL"]].dropna()
    rows = []
    for c in ["agp", "RESEMAVAL", "insecurity_raw", "trust_raw"]:
        m = (f[c] * f.W_WEIGHT).groupby(f.country).sum() / f.W_WEIGHT.groupby(f.country).sum()
        rows.append({"measure": c, "n": len(f), "countries": len(m), "mean": np.average(f[c], weights=f.W_WEIGHT),
                     "country_min": m.min(), "country_max": m.max(), "country_mean": m.mean(),
                     "sd_between": m.std(), "sd_within": f[c].groupby(f.country).std().mean()})
    pd.DataFrame(rows).to_csv(os.path.join(TABLES, "ch5_wave7_descriptives.csv"), index=False, float_format="%.6g")
    return d, t, s, pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 200, "display.max_rows", 200)
    for x in main()[1:]:
        print(x.round(4).to_string(index=False), "\n")
