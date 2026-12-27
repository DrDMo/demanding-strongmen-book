"""
10_ch9_robustness.py
====================
Chapter 9: does the link between AGP and autocratization onset survive other
measures, samples and lags, and direct controls for rival explanations?

Every row is a distinct logit. "same" models use AGP from the wave in which onset is
observed; "lagged" models use the previous wave (the Chapter 6 design). Every AGP
variant is standardized within wave, as the main score is, so coefficients compare.
Rival explanations are measured directly:
  GDP per capita and growth, polyarchy, political polarization (V-Dem v14, the year
  before the wave window opens), region (V-Dem six-region scheme), and country means of
  institutional trust, interpersonal trust and postmaterialism (WVS trend file, same
  survey as the AGP score).
Not in the data, so not tested: unemployment, income inequality, civilization, religion,
populist vote share.

Produces results/tables/ch9_robustness_all.csv, ch9_robustness_summary.csv
         results/figures/ch9_robustness_forest.png

Author: Darin R. Molnar
"""
import os, sys
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RAW, PROC, TABLES, FIGS

WINDOW = {3: (1995, 1999), 4: (1999, 2004), 5: (2004, 2009), 6: (2009, 2015), 7: (2015, 2022)}
WEST = 5  # e_regionpol_6C: Western Europe and North America (with Australia and New Zealand)


def z(s):
    return (s - s.mean()) / s.std()


def build_panel():
    agp = pd.read_parquet(os.path.join(PROC, "agp_country_wave.parquet"))
    raw = pd.read_parquet(os.path.join(PROC, "country_wave_raw.parquet"))
    for f in (agp, raw):
        f[["country_num", "wave_chron"]] = f[["country_num", "wave_chron"]].astype(float).astype(int)
    items = ["agp_mean", "agp_leader_mean", "agp_army_mean", "agp_nodem_mean"]
    p = agp.merge(raw.drop_duplicates(["country_num", "wave_chron"])[["country_num", "wave_chron", *items]],
                  on=["country_num", "wave_chron"], how="left")

    cols = ["S003", "S002VS", "COUNTRY_ALPHA", "S017", "A165", "Y002", "E069_07", "E069_11", "E069_12"]
    w = pd.read_parquet(os.path.join(RAW, "wvs_trend", "wvs_trend_analytic.parquet"), columns=cols)
    iso = w[["S003", "COUNTRY_ALPHA"]].dropna().drop_duplicates("S003")
    p["iso3"] = p.country_num.map(dict(zip(iso.S003.astype(int), iso.COUNTRY_ALPHA)))
    for c in cols[4:]:
        w[c] = w[c].where(w[c] > 0)
    w["inst_trust"] = 5 - w[["E069_07", "E069_11", "E069_12"]].mean(axis=1)  # parliament, government, parties
    w["social_trust"] = (w.A165 == 1).astype(float).where(w.A165.notna())
    cov = ["inst_trust", "social_trust", "Y002"]
    m = w.groupby(["S003", "S002VS"])[cov].mean().reset_index()
    m[["S003", "S002VS"]] = m[["S003", "S002VS"]].astype(int)
    p = p.merge(m, left_on=["country_num", "wave_chron"], right_on=["S003", "S002VS"], how="left")

    ert = pd.read_csv(os.path.join(RAW, "vdem_ert", "ert.csv"), low_memory=False,
                      usecols=["country_text_id", "year", "aut_ep_start_year", "dem_ep_start_year"])
    starts = {k: ert[["country_text_id", k]].dropna().drop_duplicates() for k in ["aut_ep_start_year", "dem_ep_start_year"]}

    def began(iso3, wave, col):
        if pd.isna(iso3) or wave not in WINDOW:
            return np.nan
        s = starts[col]
        return float((s.country_text_id.eq(iso3) & s[col].between(*WINDOW[wave])).any())
    p["onset"] = [began(r.iso3, r.wave_chron, "aut_ep_start_year") for r in p.itertuples()]
    p["dem_onset"] = [began(r.iso3, r.wave_chron, "dem_ep_start_year") for r in p.itertuples()]

    vfile = next(f for f in os.listdir(os.path.join(RAW, "vdem_cy")) if f.endswith(".csv"))
    v = pd.read_csv(os.path.join(RAW, "vdem_cy", vfile), low_memory=False,
                    usecols=["country_text_id", "year", "v2x_polyarchy", "e_gdppc", "v2cacamps", "e_regionpol_6C"])
    v = v.drop_duplicates(["country_text_id", "year"]).set_index(["country_text_id", "year"])
    before = [(i, WINDOW[k][0] - 1) if k in WINDOW else (i, 0) for i, k in zip(p.iso3, p.wave_chron)]
    five = [(i, y - 5) for i, y in before]
    now, then = v.reindex(before).reset_index(drop=True), v.reindex(five).reset_index(drop=True)
    p["polyarchy"], p["polarization"] = now.v2x_polyarchy, now.v2cacamps
    p["log_gdppc"] = np.log(now.e_gdppc)
    p["growth"] = (np.log(now.e_gdppc) - np.log(then.e_gdppc)) / 5
    region = v.e_regionpol_6C.groupby(level=0).last()
    p["region"] = p.iso3.map(region)

    p["leader_nodem"] = p[["agp_leader_mean", "agp_nodem_mean"]].mean(axis=1)
    p["army_weighted"] = .25 * p.agp_leader_mean + .5 * p.agp_army_mean + .25 * p.agp_nodem_mean
    alt = ["agp_mean", "agp_leader_mean", "agp_army_mean", "agp_nodem_mean", "leader_nodem", "army_weighted"]
    p[alt] = p.groupby("wave_chron")[alt].transform(z)
    p = p.sort_values(["country_num", "wave_chron"])
    survey = ["agp_score", "agp_mean", "agp_leader_mean", "agp_army_mean", "agp_nodem_mean",
              "leader_nodem", "army_weighted", "inst_trust", "social_trust", "Y002"]
    p[[c + "_lag" for c in survey]] = p.groupby("country_num")[survey].shift(1)
    p["agp_score_lag2"] = p.groupby("country_num").agp_score.shift(2)
    return p.dropna(subset=["agp_score", "onset"]).reset_index(drop=True)


def fit(name, family, d, agp="agp_score", controls="", cont=(), outcome="onset"):
    d = d.dropna(subset=[agp, outcome, *cont, *(["region"] if "region" in controls else [])]).copy()
    assert d[agp].std() > 0 and all(d[c].std() > 0 for c in cont), name
    d["AGP"] = d[agp]
    for c in cont:
        d[c] = z(d[c])
    f = f"{outcome} ~ AGP" + "".join(f" + {c}" for c in cont) + controls
    m = smf.logit(f, d).fit(disp=0, maxiter=200)
    c = smf.logit(f, d).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": d.country_num})
    base = smf.logit(f"{outcome} ~ AGP", d).fit(disp=0)  # AGP alone on the same rows
    b = m.params["AGP"]
    return {"spec": name, "family": family, "n_obs": len(d), "n_events": int(d[outcome].sum()), "countries": d.country_num.nunique(),
            "agp_coef": b, "agp_se": m.bse["AGP"], "agp_pval": m.pvalues["AGP"], "agp_or": np.exp(b),
            "agp_pval_clustered": c.pvalues["AGP"], "agp_coef_alone_same_rows": base.params["AGP"], "converged": m.mle_retvals["converged"],
            "controls": "; ".join(f"{x} {m.params[x]:+.2f} (p={m.pvalues[x]:.3f})" for x in cont)}


def main():
    p = build_panel()
    lag = p.dropna(subset=["agp_score_lag"])
    west, rest = p[p.region == WEST], p[p.region.notna() & (p.region != WEST)]
    R = [fit("Primary: same wave", "primary", p), fit("Primary: lagged one wave", "primary", lag, "agp_score_lag")]
    # the two estimates printed in the first edition must reproduce
    assert R[0]["n_obs"] == 325 and abs(R[0]["agp_coef"] - .6564) < .001, R[0]
    assert R[1]["n_obs"] == 220 and abs(R[1]["agp_coef"] - .6597) < .001, R[1]
    for n, c in {"Unweighted mean of three items": "agp_mean", "Strong-leader item only": "agp_leader_mean",
                 "Army-rule item only": "agp_army_mean", "Democracy item only": "agp_nodem_mean",
                 "Leader and democracy items": "leader_nodem", "Army item double-weighted": "army_weighted"}.items():
        R += [fit(n, "measurement", p, c), fit(n + ", lagged", "measurement", lag, c + "_lag")]
    R += [fit("Lagged two waves", "specification", p, "agp_score_lag2"),
          fit("Excluding Wave 3", "specification", p[p.wave_chron > 3]), fit("Excluding Wave 7", "specification", p[p.wave_chron < 7]),
          fit("Waves 5 to 7 only", "specification", p[p.wave_chron > 4]),
          fit("Wave fixed effects", "specification", p, controls=" + C(wave_chron)"),
          fit("Wave fixed effects, lagged", "specification", lag, "agp_score_lag", " + C(wave_chron)"),
          fit("Country-waves with 200+ respondents", "specification", p[p.n >= 200]),
          fit("Western countries only", "specification", west), fit("Non-Western countries only", "specification", rest),
          fit("Non-Western countries only, lagged", "specification", rest, "agp_score_lag")]
    # temporal moderation: does the association change from wave to wave? (wave centered on Wave 5)
    q = p.assign(AGP=p.agp_score, w=p.wave_chron - 5)
    ix = smf.logit("onset ~ AGP * w", q).fit(disp=0)
    R.append({**fit("AGP by wave (main effect at Wave 5)", "specification", p),
              "agp_coef": ix.params["AGP"], "agp_se": ix.bse["AGP"], "agp_pval": ix.pvalues["AGP"], "agp_or": np.exp(ix.params["AGP"]),
              "agp_pval_clustered": np.nan, "controls": f"AGP x wave {ix.params['AGP:w']:+.2f} (SE {ix.bse['AGP:w']:.2f}, p={ix.pvalues['AGP:w']:.3f})"})
    rng = np.random.default_rng(2025)
    perm = [fit("x", "x", p.assign(shuffled=rng.permutation(p.agp_score)), "shuffled") for _ in range(200)]
    R.append({**fit("Shuffled AGP (mean of 200 shuffles)", "placebo", p.assign(shuffled=rng.permutation(p.agp_score)), "shuffled"),
              "agp_coef": np.mean([x["agp_coef"] for x in perm]), "agp_se": np.std([x["agp_coef"] for x in perm]),
              "agp_or": np.exp(np.mean([x["agp_coef"] for x in perm])), "agp_pval": np.nan, "agp_pval_clustered": np.nan,
              "controls": f"{np.mean([x['agp_coef'] >= R[0]['agp_coef'] for x in perm]):.3f} of shuffles reach the real coefficient"})
    R += [fit("Democratization onset", "placebo", p, outcome="dem_onset"),
          fit("Democratization onset, lagged", "placebo", lag, "agp_score_lag", outcome="dem_onset")]
    L = lambda c: [x + "_lag" if x in ("inst_trust", "social_trust", "Y002") else x for x in c]
    for n, fam, cont, ctl in [
            ("GDP per capita", "economic", ["log_gdppc"], ""), ("Five-year growth", "economic", ["growth"], ""),
            ("GDP per capita and growth", "economic", ["log_gdppc", "growth"], ""),
            ("Region fixed effects", "cultural", [], " + C(region)"), ("Postmaterialist values", "cultural", ["Y002"], ""),
            ("Level of electoral democracy", "political", ["polyarchy"], ""), ("Political polarization", "political", ["polarization"], ""),
            ("Institutional trust", "trust", ["inst_trust"], ""), ("Interpersonal trust", "trust", ["social_trust"], ""),
            ("All of the above except region", "joint", ["log_gdppc", "growth", "Y002", "polyarchy", "polarization", "inst_trust", "social_trust"], "")]:
        R += [fit(n, fam, p, controls=ctl, cont=cont), fit(n + ", lagged", fam, lag, "agp_score_lag", ctl, L(cont))]
    t = pd.DataFrame(R)
    assert t.converged.all(), t[~t.converged]
    t.to_csv(os.path.join(TABLES, "ch9_robustness_all.csv"), index=False, float_format="%.4f")
    real = t[t.family != "placebo"]
    s = real.assign(sig=real.agp_pval < .05).groupby("family", sort=False).agg(
        n=("spec", "size"), n_sig=("sig", "sum"), min_coef=("agp_coef", "min"), max_coef=("agp_coef", "max"))
    s.to_csv(os.path.join(TABLES, "ch9_robustness_summary.csv"), float_format="%.4f")

    fig, ax = plt.subplots(figsize=(8, len(t) * .24))
    y = np.arange(len(t))[::-1]
    ax.errorbar(t.agp_coef, y, xerr=1.96 * t.agp_se, fmt="o", ms=4, capsize=2, color="#1f4e79")
    ax.axvline(0, color="black", lw=.8, ls="--")
    ax.set_yticks(y, t.spec, fontsize=7)
    ax.set_xlabel("AGP coefficient per standard deviation (95% CI)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "ch9_robustness_forest.png"), dpi=150)
    return p, t, s


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_columns", 30, "display.max_colwidth", 150)
    p, t, s = main()
    print(t.drop(columns=["family", "converged"]).round(3).to_string(index=False), "\n", s)
    print("West:", sorted(p[p.region == WEST].iso3.unique()), p[p.region.isna()].iso3.unique())
