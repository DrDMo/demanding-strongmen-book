"""Figures 5.1, 5.2 and 5.4 from the Table 5.1 models (06b_ch5_table51.py). Author: Darin R. Molnar"""
import os, sys, importlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import FIGS
d, t, _, _ = importlib.import_module("06b_ch5_table51").main()
plt.rcParams.update({"font.size": 14, "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .3, "axes.axisbelow": True})
stars = lambda p: "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."
num = lambda b: f"{b:+.3f}".replace("-", "−")
b = t.set_index(["model", "predictor"])
N = int(b.loc["M1_main"].n.iloc[0])

fig, axes = plt.subplots(1, 3, figsize=(12.75, 5.48))
C = {"insecurity": ("Economic Insecurity", "#E08E1B"), "inst_trust": ("Institutional Trust", "#3A6EA5"), "emancipative": ("Emancipative Values", "#7D51A0")}
for ax, m, title in zip(axes, ["M3_leader", "M4_army", "M5_nodem"], ["Strong Leader", "Army Rule", "Anti-Democracy"]):
    for i, (k, (_, c)) in enumerate(C.items()):
        r = b.loc[(m, k)]; e = 1.96 * r.se
        ax.bar(i, r.coef, .65, color=c, yerr=e, capsize=4, error_kw={"lw": 1.2})
        up = r.coef > 0
        ax.annotate(stars(r.pval), (i, r.coef + (e if up else -e)), (0, 5 if up else -5), textcoords="offset points", ha="center", va="bottom" if up else "top")
    ax.axhline(0, color="black", ls="--", lw=1); ax.margins(y=.18); ax.set_xticks([]); ax.set_title(title)
fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in C.values()], [n for n, _ in C.values()], loc="lower center", ncol=3)
fig.suptitle("Figure 5.1. Predictor Effects by AGP Item\n(OLS with Country Fixed Effects, WVS Wave 7)", fontweight="bold")
fig.tight_layout(rect=(0, .09, 1, 1)); fig.savefig(os.path.join(FIGS, "fig5_1.png"), dpi=150); plt.close(fig)

L = {"inst_trust": "Institutional trust", "income": "Income", "insecurity": "Economic insecurity", "urban": "Urban (vs. rural)",
     "male": "Male (vs. female)", "age": "Age", "edu": "Education", "emancipative": "Emancipative values"}
r = b.loc["M1_main"].sort_values("coef")
fig, ax = plt.subplots(figsize=(10.1, 6.9))
ax.barh([L[k] for k in r.index], r.coef, color=["#3A6EA5" if c > 0 else "#C0392B" for c in r.coef], xerr=1.96 * r.se, capsize=4, height=.62, error_kw={"lw": 1.2})
for i, (c, s, p) in enumerate(zip(r.coef, r.se, r.pval)):
    x = c + np.sign(c) * (1.96 * s + .004)
    ax.text(x, i, f"β={num(c)}{' ' if p >= .05 else ''}{stars(p)}", ha="left" if c > 0 else "right", va="center", fontsize=12)
ax.axvline(0, color="black", ls="--", lw=1); ax.set_xlim(-.165, .095); ax.set_xlabel("Regression Coefficient (β)")
ax.set_title(f"Figure 5.2. Individual-Level Predictors of AGP\n(OLS with Country Fixed Effects, WVS Wave 7; N = {N:,})", pad=18)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig5_2.png"), dpi=150); plt.close(fig)

m = b.loc["M2_interact"]; x = np.linspace(-1.5, 2.5, 50)
s = d.dropna(subset=["emancipative", "insecurity", "agp"])
fig, ax = plt.subplots(figsize=(10.3, 6.8))
for q, lab, c, ls in [(s.emancipative.quantile(.1), "Low emancipative values (10th pctile)", "#C0392B", "-"),
                      (0, "Mean emancipative values", "#666666", "--"), (s.emancipative.quantile(.9), "High emancipative values (90th pctile)", "#3A6EA5", ":")]:
    ax.plot(x, m.y_mean.iloc[0] + m.coef["emancipative"] * q + m.coef["insecurity"] * x + m.coef["insec_x_emancip"] * q * x, color=c, ls=ls, lw=2.4, label=lab)
ax.set_ylim(1.9, 2.3); ax.legend(fontsize=12, loc="upper right"); ax.set_xlabel("Economic Insecurity (standardized)"); ax.set_ylabel("Predicted AGP")
i = m.loc["insec_x_emancip"]
ax.text(.02, .03, f"Interaction β = {i.coef:+.4f} (p = {i.pval:.2f}), not significant".replace("-", "−"), transform=ax.transAxes, fontsize=12, color="#444444")
ax.set_title("Figure 5.4. Backlash Conditionality: Insecurity × Emancipative Values\n(Marginal Predictions from Model 2, Country Fixed Effects Absorbed)", pad=18, fontsize=14.5)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig5_4.png"), dpi=150)
print(s.insecurity.quantile([.01, .99]).tolist())
