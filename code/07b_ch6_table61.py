"""
07b_ch6_table61.py
==================
Chapter 6, Table 6.1: does AGP in the previous survey wave predict the onset of autocratization?

Standard errors are clustered by country. The 2026 printing said so too, but printed unclustered ones; those are
kept in the output (se_unclustered) and must reproduce. Produces results/tables/ch6_table61.csv.
"""
import importlib
import os
import sys
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RAW, TABLES

if __name__ == "__main__":
    ch9 = importlib.import_module("10_ch9_robustness")
    p = ch9.build_panel().dropna(subset=["agp_score_lag"]).copy()
    folder = os.path.join(RAW, "vdem_cy")
    v = pd.read_csv(os.path.join(folder, next(f for f in os.listdir(folder) if f.endswith(".csv"))),
                    usecols=["country_text_id", "year", "v2x_polyarchy"])
    p["polyarchy"] = [v[(v.country_text_id == i) & v.year.between(*ch9.WINDOW[w])].v2x_polyarchy.mean()
                      for i, w in zip(p.iso3, p.wave_chron)]
    d = p.dropna(subset=["polyarchy"]).rename(columns={"agp_score_lag": "agp_lag1"})
    d["year_trend"] = d.wave_year - 2000
    rows = []
    # region 6 (Asia-Pacific) is the reference, as in the printed constant
    for m, f in {"M1": "agp_lag1", "M2": "agp_lag1 + polyarchy", "M3": "agp_lag1 + polyarchy + year_trend",
                 "M4": "agp_lag1 + polyarchy + year_trend + C(region, Treatment(6))"}.items():
        fit = smf.logit("onset ~ " + f, d)
        plain = fit.fit(disp=0)
        clus = fit.fit(disp=0, cov_type="cluster", cov_kwds={"groups": d.country_num})
        ame = dict(zip(plain.params.index[1:], plain.get_margeff().margeff))
        for t in ("agp_lag1", "polyarchy", "year_trend", "Intercept"):
            if t in plain.params:
                rows.append({"model": m, "term": t, "coef": plain.params[t], "se": clus.bse[t], "pval": clus.pvalues[t],
                             "se_unclustered": plain.bse[t], "ame": ame.get(t), "n_obs": len(d), "n_events": int(d.onset.sum()),
                             "n_countries": d.country_num.nunique(), "pseudo_r2": plain.prsquared, "loglik": plain.llf,
                             "auc": roc_auc_score(d.onset, plain.predict(d))})
    r = pd.DataFrame(rows)
    a = r[r.term == "agp_lag1"]
    assert a.coef.round(3).tolist() == [0.638, 0.714, 0.782, 0.662] and a.se_unclustered.round(3).tolist() == [0.199, 0.223, 0.228, 0.260]
    r.to_csv(os.path.join(TABLES, "ch6_table61.csv"), index=False, float_format="%.6g")
    print(r.round(4).to_string(index=False))
