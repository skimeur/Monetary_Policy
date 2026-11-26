# ============================================================
# Stock & Watson (2007, JMCB) — Table 2 (GDP inflation)
#  - Std. dev. of Delta pi_t and its first eight autocorrelations
#    (Bartlett standard errors; bold = significant at 5%, two-sided)
#  - 90% CI for the largest AR root of pi_t: Stock (1991) inversion of the
#    ADF t-statistic (constant, no trend). We use 4 lagged differences with
#    pre-sample observations for the lags; this reproduces the published
#    intervals (0.884-1.030; 0.852-1.032) to within 0.002.
# Data: authors' p_gdp.q47.
#
# Implementation note: the lag choice matters. With AIC lags chosen inside
# each subsample (0 lags for 1960–1983) the first interval is 0.81–1.02.
# ============================================================

import os
from stock2007_utils import ROOT, read_q47, inflation, acf_with_se, stock91_ci, fmt_ci, write_tex

os.chdir(ROOT)

pi = inflation(read_q47("p_gdp.q47"))
dpi = pi.diff()

SAMPLES = [("1960Q1", "1983Q4"), ("1984Q1", "2004Q4")]
SW = {  # SW (2007) Table 2
    "sd": ["1.30", "0.91"],
    "acf": [[-0.187, -0.148, -0.006, 0.150, -0.048, -0.011, -0.062, 0.001],
            [-0.416, -0.084, -0.117, 0.395, -0.268, -0.020, -0.000, 0.304]],
    "se": [[0.102, 0.106, 0.108, 0.108, 0.110, 0.110, 0.110, 0.110],
           [0.109, 0.127, 0.127, 0.129, 0.142, 0.148, 0.148, 0.148]],
    "ci": ["0.884--1.030", "0.852--1.032"],
}

res = []
for a, b in SAMPLES:
    x = dpi.loc[a:b]
    r, se, sig, T = acf_with_se(x)
    lo, hi, t_adf, T_adf, lo_tr, hi_tr = stock91_ci(pi, a, b, k=4)
    res.append(dict(sd=float(x.std(ddof=1)), acf=r, se=se, sig=sig, T=T,
                    ci=fmt_ci(lo, hi, lo_tr, hi_tr), t_adf=t_adf))
    print(f"{a}-{b}: sd={x.std(ddof=1):.3f}  ADF(4) t={t_adf:.2f}  CI={lo:.3f}-{hi:.3f}  T={T}")


def cell(v, s, bold):
    c = f"{v:.3f} ({s:.3f})"
    return r"\textbf{" + c + "}" if bold else c


L = [r"\begin{table}[htbp]\centering",
     r"\caption{Summary statistics, GDP inflation: replication of \citet{stock2007has}, Table~2}",
     r"\label{tab:sw_table2_replication}",
     r"\begin{tabular}{lcccc}", r"\toprule",
     r" & \multicolumn{2}{c}{1960Q1--1983Q4} & \multicolumn{2}{c}{1984Q1--2004Q4} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
     r" & Replication & SW (2007) & Replication & SW (2007) \\", r"\midrule",
     r"Std.\ dev.\ of $\Delta\pi_t$ & " + f"{res[0]['sd']:.2f} & {SW['sd'][0]} & {res[1]['sd']:.2f} & {SW['sd'][1]}" + r" \\"]
for k in range(8):
    cells = []
    for j in range(2):
        cells.append(cell(res[j]["acf"][k], res[j]["se"][k], res[j]["sig"][k]))
        sw_v, sw_s = SW["acf"][j][k], SW["se"][j][k]
        cells.append(cell(sw_v, sw_s, abs(sw_v) > 1.96 * sw_s))
    L.append(rf"$\rho_{k + 1}$ & " + " & ".join(cells) + r" \\")
L += [r"90\% CI, largest AR root of $\pi_t$ & " + f"{res[0]['ci']} & {SW['ci'][0]} & {res[1]['ci']} & {SW['ci'][1]}" + r" \\",
      r"ADF $t$-statistic (4 lags) & " + f"{res[0]['t_adf']:.2f} & & {res[1]['t_adf']:.2f} &" + r" \\",
      r"$T$ & " + f"{res[0]['T']} & & {res[1]['T']} &" + r" \\",
      r"\bottomrule", r"\end{tabular}",
      r"\begin{minipage}{0.95\linewidth}\footnotesize\vspace{0.3em}",
      r"\textit{Notes:} Autocorrelations of $\Delta\pi_t$ with Bartlett standard errors in parentheses; "
      r"bold entries are significant at the 5\% level (two-sided; applied to the published values as well). "
      r"The confidence interval inverts the ADF $t$-statistic (constant, no trend, four lagged differences, "
      r"pre-sample observations used for the lags) using the local-to-unity asymptotics of Stock (1991), "
      r"$\rho = 1 + c/T$, with the null distribution simulated. Data: authors' \texttt{p\_gdp.q47}. "
      r"Code: \texttt{code/stock2007\_2\_1.py}.",
      r"\end{minipage}", r"\end{table}"]
write_tex("stock2007_table2.tex", "\n".join(L))
