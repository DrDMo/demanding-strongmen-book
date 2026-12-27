"""
09_ch8_ebb.py
=============
Chapter 8: did authoritarian demand recede between survey waves?

Table 8.1 compares each country with itself in its previous surveyed wave, on two scales:
  relative  agp_score, standardized within each wave: position among the countries surveyed then
  absolute  the mean of the three items on their original 1-4 scale, divided by its SD over all
            347 country-waves, so that both scales use the same 0.20 SD threshold

Also shows why the chapter's incidence definition of ebb cannot be applied with the relative score:
average demand is zero in every wave, so estimated risk cannot rise or fall for the world as a whole.

Produces: results/tables/ch8_transitions.csv, ch8_transitions_by_country.csv, ch8_incidence_check.csv
Run after 04_agp_scores.py.
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PROC, TABLES

THRESHOLD = 0.20
ITEMS = ["agp_leader", "agp_army", "agp_nodem"]


def rates(change):
    return pd.Series({"n": len(change), "mean_change": change.mean(),
                      "fall_pct": 100 * (change <= -THRESHOLD).mean(),
                      "rise_pct": 100 * (change >= THRESHOLD).mean()})


if __name__ == "__main__":
    ivs = pd.read_parquet(os.path.join(PROC, "ivs_individual.parquet"),
                          columns=["country_num", "wave_chron", "weight"] + ITEMS).dropna()
    ivs["x"] = ivs[ITEMS].mean(axis=1) * ivs["weight"]
    g = ivs.groupby(["country_num", "wave_chron"])[["x", "weight"]].sum()
    raw = (g["x"] / g["weight"]).rename("raw").reset_index()

    agp = pd.read_parquet(os.path.join(PROC, "agp_country_wave.parquet"))[["country_num", "wave_chron", "agp_score"]]
    d = agp.merge(raw, on=["country_num", "wave_chron"], how="left", validate="1:1")
    assert d["raw"].notna().all() and d["raw"].between(1, 4).all()
    raw_sd = d["raw"].std()
    d["absolute"] = d["raw"] / raw_sd
    d = d.rename(columns={"agp_score": "relative"}).sort_values(["country_num", "wave_chron"])
    for c in ("relative", "absolute", "raw", "wave_chron"):
        d["d_" + c] = d.groupby("country_num")[c].diff()
    t = d.dropna(subset=["d_relative"]).copy()
    t["to_wave"] = t["wave_chron"].astype(int)
    t["from_wave"] = (t["wave_chron"] - t["d_wave_chron"]).astype(int)

    rows = []
    for scale in ("relative", "absolute"):
        by = t.groupby(["from_wave", "to_wave"])["d_" + scale].apply(rates).unstack().reset_index()
        rows += [by.assign(scale=scale),
                 pd.DataFrame([{"from_wave": "all", "to_wave": "all", **rates(t["d_" + scale]), "scale": scale}])]
    out = pd.concat(rows, ignore_index=True)
    out["mean_change_points"] = np.where(out["scale"] == "absolute", out["mean_change"] * raw_sd, np.nan)
    out.to_csv(os.path.join(TABLES, "ch8_transitions.csv"), index=False, float_format="%.4f")

    # the relative counts are the ones the 2026 printing reported: 232 transitions, 40.1% falls, 29.7% rises
    r = rates(t["d_relative"])
    assert (int(r["n"]), round(r["fall_pct"], 1), round(r["rise_pct"], 1)) == (232, 40.1, 29.7)

    by_country = t.groupby("country_num").agg(
        n=("raw", "size"), relative_falls=("d_relative", lambda s: (s <= -THRESHOLD).sum()),
        absolute_falls=("d_absolute", lambda s: (s <= -THRESHOLD).sum()),
        first_to_last_points=("d_raw", "sum")).reset_index()
    by_country.to_csv(os.path.join(TABLES, "ch8_transitions_by_country.csv"), index=False, float_format="%.4f")

    # share of surveyed countries above each ten-year risk threshold, Chapter 7's model, by wave
    p = 1 / (1 + np.exp(-(-1.735 + 0.660 * d["relative"])))
    p10 = 1 - (1 - p) ** 2              # two survey waves, as in 08_ch7_forecasting.py
    inc = pd.DataFrame({f"above_{k:.2f}": (p10 >= k).groupby(d["wave_chron"]).mean() for k in (.25, .30, .35, .40)})
    inc.insert(0, "countries", d.groupby("wave_chron").size())
    inc.to_csv(os.path.join(TABLES, "ch8_incidence_check.csv"), float_format="%.4f")

    print(out.round(3).to_string(index=False))
    print(f"\nSD of country-wave means on the 1-4 scale: {raw_sd:.3f}; threshold = {THRESHOLD * raw_sd:.3f} points")
    same = (np.sign(t["d_relative"]) == np.sign(t["d_absolute"])).mean()
    print(f"relative and absolute change agree in sign: {same:.1%}")
    print(f"countries: {len(by_country)}; with a relative fall {(by_country.relative_falls > 0).sum()}, "
          f"with an absolute fall {(by_country.absolute_falls > 0).sum()}")
    f = t[t["d_relative"] <= -THRESHOLD]
    print(f"of {len(f)} relative falls, {(f['d_absolute'] <= -THRESHOLD).sum()} are absolute falls and "
          f"{(f['d_absolute'] > 0).sum()} are absolute rises")
    print(inc.round(3))
