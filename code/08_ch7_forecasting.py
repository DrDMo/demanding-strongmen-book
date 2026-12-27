"""
08_ch7_forecasting.py
=====================
Chapter 7: ten-year autocratization risk forecasts from the Chapter 6 lagged hazard model.

The model has one predictor, the previous wave's AGP score. Each country's latest score
(Wave 6 or 7; countries already in an episode in 2022 are left out of the tables) is
carried through two consecutive wave windows (about ten years):
    P(onset within ten years) = 1 - (1 - p)^2
2,500 draws from the coefficient distribution and from each score's standard error give the
80% intervals. The two scenarios move every country's score by half a standard deviation.
Insecurity, institutional trust, values and democracy scores are not in the model, so no
scenario is run on them.

A hold-out check fits the model on onsets in Waves 4-6 and predicts Wave 7.

Produces results/tables/ch7_forecasts_10yr.csv, ch7_table71_72.csv, ch7_holdout.csv
         results/figures/ch7_forecast_top20.png

Author: Darin R. Molnar
"""
import os, sys, importlib
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RAW, TABLES, FIGS
build_panel = importlib.import_module("10_ch9_robustness").build_panel

N_SIM, SHIFT = 2500, 0.5
# V-Dem e_regionpol_7C: Southeast Asia, Australia and New Zealand are in 6; the Caucasus is in 7
REGION = {1: "Eastern Europe", 2: "Latin America & Caribbean", 3: "Middle East & North Africa",
          4: "Sub-Saharan Africa", 5: "Western Europe & North America", 6: "East Asia & Pacific", 7: "South & Central Asia"}
NOT_IN_VDEM = {"AND": 5, "MAC": 6, "NIR": 5, "PRI": 2}  # surveyed territories V-Dem does not code


def auc(y, s):
    r = pd.Series(np.asarray(s)).rank().to_numpy()
    y = np.asarray(y) == 1
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def main():
    p = build_panel()
    lag = p.dropna(subset=["agp_score_lag"])
    m = smf.logit("onset ~ agp_score_lag", lag).fit(disp=0)
    print(f"model: n={len(lag)}, b0={m.params.iloc[0]:.3f}, b1={m.params.iloc[1]:.3f} (SE {m.bse.iloc[1]:.3f})")

    now = p.sort_values("wave_chron").groupby("country_num").tail(1).set_index("iso3")
    now = now[now.wave_chron >= 6]  # no forecast from a survey older than Wave 6
    v = pd.read_csv(os.path.join(RAW, "vdem_cy", next(f for f in os.listdir(os.path.join(RAW, "vdem_cy")) if f.endswith(".csv"))),
                    usecols=["country_text_id", "e_regionpol_7C"], low_memory=False).dropna().drop_duplicates("country_text_id", keep="last")
    code = {**dict(zip(v.country_text_id, v.e_regionpol_7C)), **NOT_IN_VDEM}
    now["region"] = [REGION[code[i]] for i in now.index]
    ert = pd.read_csv(os.path.join(RAW, "vdem_ert", "ert.csv"), usecols=["country_text_id", "year", "aut_ep"], low_memory=False)
    ongoing = set(ert[(ert.year == 2022) & (ert.aut_ep == 1)].country_text_id)
    now["in_episode_2022"] = now.index.isin(ongoing)

    rng = np.random.default_rng(42)
    b = rng.multivariate_normal(m.params, m.cov_params(), size=N_SIM)
    out = now[["country_num", "wave_chron", "agp_score", "region", "in_episode_2022"]].copy()
    draws = {}
    noise = rng.normal(size=(N_SIM, len(now))) * now.agp_score_se_z.to_numpy()
    for name, shift in {"baseline": 0, "higher": SHIFT, "lower": -SHIFT}.items():
        x = now.agp_score.to_numpy() + noise + shift
        q = 1 / (1 + np.exp(-(b[:, [0]] + b[:, [1]] * x)))
        draws[name] = d = 1 - (1 - q) ** 2
        out[f"{name}_median"] = np.median(d, axis=0)
    out["baseline_lo80"], out["baseline_hi80"] = np.percentile(draws["baseline"], [10, 90], axis=0)
    out = out.reset_index().sort_values("baseline_median", ascending=False)
    out.to_csv(os.path.join(TABLES, "ch7_forecasts_10yr.csv"), index=False, float_format="%.4f")

    risk = ~now.in_episode_2022.to_numpy()
    rows = []
    for r in list(REGION.values()) + ["All countries"]:
        k = risk & ((now.region == r).to_numpy() | (r == "All countries"))
        reg = {s: np.median(d[:, k], axis=1) for s, d in draws.items()}  # regional median, draw by draw
        lo, hi = np.percentile(reg["baseline"], [10, 90])
        med = np.median(draws["baseline"], axis=0)[k]
        rows.append({"region": r, "countries": k.sum(), "baseline": np.median(reg["baseline"]), "lo80": lo, "hi80": hi,
                     "country_min": med.min(), "country_max": med.max(),
                     "lower_demand": np.median(reg["lower"]), "higher_demand": np.median(reg["higher"])})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TABLES, "ch7_table71_72.csv"), index=False, float_format="%.4f")

    # hold-out: does last wave's AGP rank Wave 7 onsets better than chance, and than earlier-wave democracy or income?
    tr, te, H = lag[lag.wave_chron < 7], lag[lag.wave_chron == 7], []
    for name, xs in {"AGP": ["agp_score_lag"], "Democracy and income": ["polyarchy", "log_gdppc"],
                     "Democracy, income and AGP": ["polyarchy", "log_gdppc", "agp_score_lag"]}.items():
        cols = ["polyarchy", "log_gdppc", "agp_score_lag"]
        a, c = tr.dropna(subset=cols), te.dropna(subset=cols)
        f = smf.logit("onset ~ " + " + ".join(xs), a).fit(disp=0)
        s = f.predict(c)
        boot = [auc(c.onset.to_numpy()[i], s.to_numpy()[i]) for i in (rng.integers(0, len(c), len(c)) for _ in range(2000))]
        H.append({"model": name, "train_n": len(a), "train_onsets": int(a.onset.sum()), "test_n": len(c), "test_onsets": int(c.onset.sum()),
                  "auc": auc(c.onset, s), "auc_lo95": np.nanpercentile(boot, 2.5), "auc_hi95": np.nanpercentile(boot, 97.5),
                  "mean_predicted": s.mean(), "observed_rate": c.onset.mean(), "brier": ((s - c.onset) ** 2).mean(),
                  "brier_base_rate": ((a.onset.mean() - c.onset) ** 2).mean()})
    H = pd.DataFrame(H)
    H.to_csv(os.path.join(TABLES, "ch7_holdout.csv"), index=False, float_format="%.4f")

    top = out[~out.in_episode_2022].head(20)[::-1]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top.iso3, top.baseline_median, color="#C0392B", alpha=.75, capsize=3,
            xerr=[top.baseline_median - top.baseline_lo80, top.baseline_hi80 - top.baseline_median])
    ax.set_xlabel("Ten-year probability of autocratization onset (median, 80% interval)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "ch7_forecast_top20.png"), dpi=150)
    return out, t, H


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_rows", 200, "display.max_columns", 30)
    o, t, H = main()
    a = o[~o.in_episode_2022]
    print(t.round(3).to_string(index=False), "\n", H.round(3).T, "\n", a.round(2).to_string(index=False))
    print("excluded", sorted(o[o.in_episode_2022].iso3), "| latest wave", a.wave_chron.value_counts().to_dict())
    for lo, hi in [(0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, 1)]:
        print(lo, hi, ((a.baseline_median >= lo) & (a.baseline_median < hi)).sum())
