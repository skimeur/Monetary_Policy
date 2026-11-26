# ============================================================
# Stock & Watson (2007, JMCB) — Section 1.2 / Table 1 replication (subset)
# Models: AR(AIC), AO, PC-u, PC-Delta u
# Pseudo out-of-sample (recursive) DIRECT multi-step forecasts, h = 1, 2, 4, 8
#
# Data: authors' files p_gdp.q47 (GDP price index), urate.q47 (unemployment),
#       1947Q1-2004Q4. Estimation starts 1960Q1 (earlier data only as lags),
#       initial window 1960Q1-1969Q4, forecast origins 1970Q1-2004Q4,
#       split by ORIGIN date into 1970Q1-1983Q4 and 1984Q1-2004Q4.
#
#   AR(AIC):  pi^h_{t+h} - pi_t = mu + alpha(B) Dpi_t + v
#   PC-u:     ... + beta u_t + delta(B) Du_t
#   PC-Du:    ... + delta(B) Du_t                 (no gap term)
#   AO:       pi^h_{t+h|t} = pi^4_t for all h
# alpha(B), delta(B) start at lag 0; lag lengths 0..4 chosen independently by
# AIC on a common estimation sample (SW Table 1 notes).
#
# Implementation notes: with lag 0 included, lags chosen on a common sample
# and errors dated by origin, the 1984–2004 AR(AIC) RMSFEs and PC relative
# MSFEs reproduce SW Table 1 to two decimals. AO at h = 1, 2 does not match
# the published 1.95 / 1.57 (h = 4, 8 do).
# ============================================================

import os
import numpy as np
import pandas as pd
from stock2007_utils import ROOT, read_q47, inflation, direct_aic_forecast, write_tex, f2

os.chdir(ROOT)

P, u = read_q47("p_gdp.q47"), read_q47("urate.q47")
pi = inflation(P)
dpi, du = pi.diff(), u.diff()
pi4 = pi.rolling(4).mean()

H = (1, 2, 4, 8)
ORIGINS = pd.period_range("1970Q1", "2004Q4", freq="Q")
LAST = pd.Period("2004Q4", freq="Q")

rows = []
for h in H:
    pih = pi.rolling(h).mean()
    for t in ORIGINS:
        if t + h > LAST:
            continue
        actual = float(pih.loc[t + h])
        f = {
            "AR_AIC": direct_aic_forecast(pi, t, h, {"dpi": dpi}),
            "AO": float(pi4.loc[t]),
            "PC_u": direct_aic_forecast(pi, t, h, {"dpi": dpi, "du": du}, fixed={"u": u}),
            "PC_du": direct_aic_forecast(pi, t, h, {"dpi": dpi, "du": du}),
        }
        rows.append({"t": t, "h": h, "actual": actual, **f})
    print(f"h={h} done")

fc = pd.DataFrame(rows)
fc["period"] = np.where(fc["t"] <= pd.Period("1983Q4", freq="Q"), "70-83", "84-04")
models = ["AR_AIC", "AO", "PC_u", "PC_du"]
for m in models:
    fc[f"se_{m}"] = (fc[m] - fc["actual"]) ** 2
msfe = fc.groupby(["period", "h"])[[f"se_{m}" for m in models]].mean()
rmsfe_ar = np.sqrt(msfe["se_AR_AIC"])
rel = msfe.div(msfe["se_AR_AIC"], axis=0)
rel.columns = models
print("\nAR(AIC) RMSFE:\n", rmsfe_ar.unstack(0).round(2))
print("\nRelative MSFE:\n", rel.round(2).unstack(0))
fc.to_csv("output/stock2007_table1_forecasts.csv", index=False)

# ------------------------------------------------------------
# LaTeX: replication vs SW (2007) Table 1
# ------------------------------------------------------------
SW = {  # SW (2007) Table 1, GDP inflation: 70-83 h=1,2,4,8 | 84-04 h=1,2,4,8
    "RMSFE": [1.72, 1.75, 1.89, 2.38, 0.78, 0.68, 0.62, 0.73],
    "AO":    [1.95, 1.57, 1.06, 1.00, 1.22, 1.10, 0.89, 0.84],
    "PC_u":  [0.85, 0.92, 0.88, 0.61, 0.95, 1.11, 1.48, 1.78],
    "PC_du": [0.87, 0.87, 0.86, 0.64, 1.06, 1.27, 1.83, 2.21],
}
ours = {
    "RMSFE": [rmsfe_ar[(p, h)] for p in ("70-83", "84-04") for h in H],
    **{m: [rel.loc[(p, h), m] for p in ("70-83", "84-04") for h in H] for m in ("AO", "PC_u", "PC_du")},
}
labels = {"RMSFE": "AR(AIC) RMSFE", "AO": "AO", "PC_u": r"PC-$u$", "PC_du": r"PC-$\Delta u$"}

L = [r"\begin{table}[htbp]\centering",
     r"\caption{Pseudo out-of-sample forecasts of GDP inflation: replication of \citet{stock2007has}, Table~1 (subset)}",
     r"\label{tab:sw2007_table1}",
     r"\resizebox{\textwidth}{!}{%",
     r"\begin{tabular}{ll*{8}{c}}", r"\toprule",
     r" & & \multicolumn{4}{c}{1970Q1--1983Q4} & \multicolumn{4}{c}{1984Q1--2004Q4} \\",
     r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
     r" & & $h=1$ & $h=2$ & $h=4$ & $h=8$ & $h=1$ & $h=2$ & $h=4$ & $h=8$ \\", r"\midrule"]
for k in ("RMSFE", "AO", "PC_u", "PC_du"):
    if k == "AO":
        L.append(r"\multicolumn{10}{l}{\textit{Relative MSFE (AR(AIC) $=1$)}} \\")
    L.append(labels[k] + r" & Replication & " + " & ".join(f2(v) for v in ours[k]) + r" \\")
    L.append(r" & SW (2007) & " + " & ".join(f2(v) for v in SW[k]) + r" \\")
    L.append(r"\addlinespace")
L += [r"\bottomrule", r"\end{tabular}}",
      r"\begin{minipage}{0.95\linewidth}\footnotesize\vspace{0.3em}",
      r"\textit{Notes:} Recursive direct forecasts of $\pi^{(h)}_{t+h}$, estimation from 1960Q1, "
      r"forecast origins split by date. Lag lengths of $\alpha_h(B)$ and $\delta_h(B)$ (lags $0$ to $4$, starting with "
      r"$\Delta\pi_t$ and $\Delta u_t$) chosen independently by AIC. First row: RMSFE of the AR(AIC) benchmark "
      r"(percentage points, annual rate); other rows: MSFE relative to AR(AIC). Data: authors' \texttt{p\_gdp.q47}, "
      r"\texttt{urate.q47}. Code: \texttt{code/stock2007\_1\_2.py}.",
      r"\end{minipage}", r"\end{table}"]
write_tex("stock2007_table1.tex", "\n".join(L))
