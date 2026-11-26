# ============================================================
# Stock & Watson (2007, JMCB) — Table 2 updated with FRED GDPDEF
# Same statistics as stock2007_2_1.py (std. dev. and autocorrelations of
# Delta pi_t, Bartlett SEs, Stock (1991) 90% CI for the largest AR root with
# ADF(4) and pre-sample lags) over the full sample and four regimes.
#
# FRED is downloaded from 1947Q1 so that Delta pi_t is defined from 1960Q1
# and pre-sample lags are available for the ADF regressions.
# ============================================================

import os
from stock2007_utils import ROOT, load_fred_gdpdef, inflation, acf_with_se, stock91_ci, fmt_ci, write_tex

os.chdir(ROOT)

pi = inflation(load_fred_gdpdef()).dropna()
dpi = pi.diff()
END = str(pi.index.max())
SAMPLES = [("1960Q1", END), ("1960Q1", "1983Q4"), ("1984Q1", "2007Q4"), ("2008Q1", "2019Q4"), ("2020Q1", END)]

cols = []
for a, b in SAMPLES:
    x = dpi.loc[a:b]
    r, se, sig, T = acf_with_se(x)
    lo, hi, t_adf, _, lo_tr, hi_tr = stock91_ci(pi, a, b, k=4)
    cols.append(dict(sd=x.std(ddof=1), r=r, se=se, sig=sig, T=T, ci=fmt_ci(lo, hi, lo_tr, hi_tr), t=t_adf))
    print(f"{a}-{b}: sd={x.std(ddof=1):.2f} t={t_adf:.2f} CI={lo:.3f}-{hi:.3f} T={T}")


def cell(v, s, b):
    c = f"{v:.3f} ({s:.3f})"
    return r"\textbf{" + c + "}" if b else c


hdr = " & ".join(f"{a}--{b}" for a, b in SAMPLES)
L = [r"\begin{table}[htbp]\centering",
     rf"\caption{{Summary statistics, GDP inflation, FRED GDPDEF, 1960Q1--{END}}}",
     r"\label{tab:sw_table2_fred}",
     r"\resizebox{\textwidth}{!}{%",
     r"\begin{tabular}{lccccc}", r"\toprule",
     r"Sample & " + hdr + r" \\", r"\midrule",
     r"Std.\ dev.\ of $\Delta\pi_t$ & " + " & ".join(f"{c['sd']:.2f}" for c in cols) + r" \\"]
for k in range(8):
    L.append(rf"$\rho_{k + 1}$ & " + " & ".join(cell(c["r"][k], c["se"][k], c["sig"][k]) for c in cols) + r" \\")
L += [r"90\% CI, largest AR root of $\pi_t$ & " + " & ".join(c["ci"] for c in cols) + r" \\",
      r"ADF $t$-statistic (4 lags) & " + " & ".join(f"{c['t']:.2f}" for c in cols) + r" \\",
      r"$T$ & " + " & ".join(str(c["T"]) for c in cols) + r" \\",
      r"\bottomrule", r"\end{tabular}}",
      r"\begin{minipage}{0.95\linewidth}\footnotesize\vspace{0.3em}",
      r"\textit{Notes:} As Table~\ref{tab:sw_table2_replication}, with FRED GDPDEF. "
      r"A ``$<$'' or ``$+$'' marks a bound at the edge of the grid $c\in[-150,15]$, $\rho=1+c/T$. "
      r"In short samples the interval is wide and the ADF asymptotics are a poor guide. "
      r"Code: \texttt{code/stock2007\_2\_1\_modern.py}.",
      r"\end{minipage}", r"\end{table}"]
write_tex("stock2007_table2_fred.tex", "\n".join(L))
