"""
05b_ch4_table41.py
==================
Table 4.1: country means of the AGP items, WVS Wave 7. Unweighted, over
respondents who answered all three items; higher = more authoritarian.

Author: Darin R. Molnar
"""

import os
import pandas as pd
from config import RAW, TABLES

ITEMS = ["Q235", "Q237", "Q238"]  # strong leader, army rule, democracy

d = pd.read_csv(os.path.join(RAW, "wvs_wave7", "WVS_Cross-National_Wave_7_csv_v6_0.csv"),
                usecols=["B_COUNTRY_ALPHA", *ITEMS], low_memory=False)
d = d[(d[ITEMS] > 0).all(axis=1)]
d["leader"], d["army"], d["nodem"] = 5 - d.Q235, 5 - d.Q237, d.Q238
d["agp"] = d[["leader", "army", "nodem"]].mean(axis=1)

g = d.groupby("B_COUNTRY_ALPHA")
t = g[["agp", "leader", "army", "nodem"]].mean()
t.insert(0, "n", g.size())
assert ((t[["leader", "army", "nodem"]].mean(axis=1) - t.agp).abs() < 1e-9).all()
t.sort_values("agp", ascending=False).to_csv(
    os.path.join(TABLES, "ch4_wave7_country_agp.csv"), float_format="%.4f", lineterminator="\n")
