"""
04b_score_check.py
==================
What the country-wave AGP score is, and whether that matters for Chapter 6.

In 04_agp_scores.py the factor model did not return usable loadings in any wave (agp_alignment_summary.csv
shows 1.0, 1.0, 1.0), so the script used its fallback of equal weights. The published agp_score is therefore the
country mean of three equally weighted items, each standardized over the wave's respondents, then
standardized across the countries in the wave. The "alignment" step subtracts one constant per wave, which the last
step removes again. Wave 5 went unweighted, because 92 respondents there have a survey weight of zero.

This script rebuilds that score exactly, then rebuilds it with real one-factor loadings, and compares Chapter 6's result.
With three indicators a one-factor model is exactly identified, so its loadings follow from the correlations.

Produces: results/tables/ch3_score_check.csv, ch3_score_check_hazard.csv
"""
import importlib
import os
import sys
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PROC, TABLES

ITEMS = ["agp_leader", "agp_army", "agp_nodem"]
KINDS = ["equal", "equal_weighted", "factor", "raw"]
z = lambda s: (s - s.mean()) / s.std()


def loadings(x):
    r = np.corrcoef(x.T)
    return np.sqrt([r[0, 1] * r[0, 2] / r[1, 2], r[0, 1] * r[1, 2] / r[0, 2], r[0, 2] * r[1, 2] / r[0, 1]])


if __name__ == "__main__":
    ivs = pd.read_parquet(os.path.join(PROC, "ivs_individual.parquet"), columns=["country_num", "wave_chron", "weight"] + ITEMS)
    ivs = ivs[ivs.wave_chron.between(3, 7)].dropna().copy()
    out, load = [], []
    for wave, d in ivs.groupby("wave_chron"):
        x = d[ITEMS].to_numpy(float)
        x = (x - x.mean(0)) / x.std(0)
        lam = loadings(x)
        load.append({"wave": int(wave), **dict(zip(ITEMS, lam.round(3)))})
        f = pd.DataFrame({"country_num": d.country_num, "w": d.weight, "equal": x.mean(1),
                          "factor": x @ (lam / (1 - lam ** 2)), "raw": d[ITEMS].mean(axis=1)})
        f["published_w"] = f.w if (f.w > 0).all() else 1.0  # 04 dropped the weights for a wave with any zero weight: Wave 5
        c = f.groupby("country_num").apply(lambda g: pd.Series(
            {"equal": np.average(g.equal, weights=g.published_w), "equal_weighted": np.average(g.equal, weights=g.w),
             "factor": np.average(g.factor, weights=g.w), "raw": np.average(g.raw, weights=g.w), "n": len(g)}), include_groups=False)
        c = c[c.n >= 50]
        c[KINDS] = c[KINDS].apply(z)
        out.append(c.reset_index().assign(wave_chron=int(wave)))
    s = pd.concat(out)
    s["country_num"] = s.country_num.astype(int)
    p = importlib.import_module("10_ch9_robustness").build_panel()
    pub = pd.read_parquet(os.path.join(PROC, "agp_country_wave.parquet")).astype({"country_num": int, "wave_chron": int})
    m = pub.merge(s.drop(columns="n"), on=["country_num", "wave_chron"], validate="1:1")
    assert len(m) == len(pub) and np.allclose(m.agp_score, m.equal, atol=1e-6), "published score is not the equal-weight mean"
    corr = m.groupby("wave_chron").apply(lambda g: g[["equal_weighted", "factor", "raw"]].corrwith(g.agp_score), include_groups=False).round(3)
    res = pd.DataFrame(load).set_index("wave").join(corr.add_prefix("corr_published_with_"))
    res.to_csv(os.path.join(TABLES, "ch3_score_check.csv"))
    print(res)

    s = s.sort_values(["country_num", "wave_chron"])
    s[[k + "_lag" for k in KINDS]] = s.groupby("country_num")[KINDS].shift(1)
    h = p.merge(s.drop(columns="n"), on=["country_num", "wave_chron"], how="left")
    rows = []
    for label, now, lag in (("published (equal item weights)", "agp_score", "agp_score_lag"),
                            ("same, Wave 5 survey-weighted", "equal_weighted", "equal_weighted_lag"), ("one-factor loadings", "factor", "factor_lag"), ("1-4 item mean", "raw", "raw_lag")):
        for timing, v in (("same wave", now), ("previous wave", lag)):
            d = h.dropna(subset=[v, "onset"])
            f = smf.logit(f"onset ~ {v}", d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d.country_num})
            rows.append({"score": label, "timing": timing, "n": len(d), "onsets": int(d.onset.sum()), "coef": f.params[v], "se": f.bse[v], "p": f.pvalues[v]})
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(TABLES, "ch3_score_check_hazard.csv"), index=False, float_format="%.4f")
    print(r.round(3).to_string(index=False))
