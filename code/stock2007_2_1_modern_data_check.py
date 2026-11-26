# ============================================================
# Stock & Watson (2007, JMCB) — data-vintage check
# Compares the authors' GDP price index (p_gdp.q47, 2005 vintage) with the
# current FRED GDPDEF over 1960Q1–1983Q4: level (rebased), inflation
# pi_t = 400 ln(P_t/P_{t-1}) and Delta pi_t, with summary statistics of the
# gaps and the figure fig/stock_watons_2007_inflation_comparison.pdf.
# ============================================================

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stock2007_utils import ROOT, read_q47, load_fred_gdpdef, inflation

os.chdir(ROOT)

A, B = "1960Q1", "1983Q4"
P_orig, P_fred = read_q47("p_gdp.q47"), load_fred_gdpdef()

df = pd.DataFrame({"P_orig": P_orig, "P_fred": P_fred})
df["pi_orig"], df["pi_fred"] = inflation(df["P_orig"]), inflation(df["P_fred"])
df["dpi_orig"], df["dpi_fred"] = df["pi_orig"].diff(), df["pi_fred"].diff()
df = df.loc[A:B].copy()
df["P_orig_reb"] = 100 * df["P_orig"] / df["P_orig"].iloc[0]
df["P_fred_reb"] = 100 * df["P_fred"] / df["P_fred"].iloc[0]
df["level_gap_reb"] = df["P_fred_reb"] - df["P_orig_reb"]
df["pi_gap"] = df["pi_fred"] - df["pi_orig"]
df["dpi_gap"] = df["dpi_fred"] - df["dpi_orig"]

# ------------------------------------------------------------
# Gap statistics and correlations
# ------------------------------------------------------------
def summarize(s: pd.Series, name: str) -> dict:
    s = s.dropna()
    return {"name": name, "n": len(s), "mean": s.mean(), "std": s.std(ddof=1),
            "p05": s.quantile(0.05), "median": s.median(), "p95": s.quantile(0.95),
            "max_abs": s.abs().max()}

stats = pd.DataFrame([summarize(df["level_gap_reb"], "Level gap (rebased, index points)"),
                      summarize(df["pi_gap"], "Inflation gap (p.p., annual rate)"),
                      summarize(df["dpi_gap"], "Delta-inflation gap")])
print(f"=== Gap summary ({A}–{B}) ===")
print(stats.round(3).to_string(index=False))

print(f"\n=== Correlations ({A}–{B}) ===")
for a, b, lab in [("P_orig_reb", "P_fred_reb", "level"), ("pi_orig", "pi_fred", "pi"),
                  ("dpi_orig", "dpi_fred", "Delta pi")]:
    print(f"corr({lab}): {df[[a, b]].dropna().corr().iloc[0, 1]:.4f}")

print("\n=== Largest |pi_gap| quarters ===")
top = df["pi_gap"].abs().sort_values(ascending=False).head(10).index
print(df.loc[top, ["pi_gap", "pi_fred", "pi_orig"]].round(2).to_string())

print(f"\nStd. dev. of Delta pi: original {df['dpi_orig'].std():.3f}, FRED {df['dpi_fred'].std():.3f}")

# ------------------------------------------------------------
# Figure: inflation from both vintages (used in the write-up)
# ------------------------------------------------------------
x = df.index.to_timestamp()
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(x, df["pi_orig"], lw=1.4, label="Stock–Watson p_gdp (2005 vintage)")
ax.plot(x, df["pi_fred"], lw=1.2, ls="--", label="FRED GDPDEF (current vintage)")
ax.set_ylabel(r"$\pi_t = 400\,\ln(P_t/P_{t-1})$")
ax.set_title(f"GDP-deflator inflation, {A}–{B}")
ax.grid(alpha=0.3)
ax.legend(frameon=False)
fig.tight_layout()
os.makedirs("fig", exist_ok=True)
fig.savefig("fig/stock_watons_2007_inflation_comparison.pdf")
print("[saved] fig/stock_watons_2007_inflation_comparison.pdf")
