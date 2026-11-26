# ============================================================
# Stock & Watson (2007, JMCB) — Table 3, blocks (a)-(d)
# IMA(1,1) / UC model for GDP inflation, p_gdp.q47
# Samples: 1960Q1–1983Q4 and 1984Q1–2004Q4
#
# (a) IMA(1,1): Delta pi_t = (1 - theta B) a_t           [ARIMA(0,1,1)]
# (b) UC local level: pi_t = tau_t + eta_t, tau_t = tau_{t-1} + eps_t
# (c) Wald tests of IMA(1,1) against ARIMA(1,1,1) (H0: ar.L1 = 0) and
#     IMA(1,4) = ARIMA(0,1,4) (H0: ma.L2 = ma.L3 = ma.L4 = 0)
# (d) ARIMA(1,0,1) without constant: (1 - phi B) pi_t = (1 - theta B) a_t
#
# Implementation notes:
#   - Wald tests use res.wald_test(R, scalar=True) (H0: R b = 0). In
#     statsmodels 0.14 wald_test has no `q` keyword. LR tests reject IMA(1,1)
#     against IMA(1,4) much more strongly than the Wald tests SW report.
#   - Block (d) is estimated WITHOUT a constant, as in SW (their phi = 0.987,
#     0.989 are reproduced; with a constant phi = 0.93, 0.91).
# Blocks (e) (stability tests) and (f) (forecast-variance decomposition)
# are not replicated.
# ============================================================

import os
import warnings
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents
from stock2007_utils import ROOT, read_q47, inflation, write_tex

warnings.filterwarnings("ignore")
os.chdir(ROOT)

pi = inflation(read_q47("p_gdp.q47"))


def sarimax(y, order, trend="n"):
    return SARIMAX(y, order=order, trend=trend, enforce_stationarity=False,
                   enforce_invertibility=False).fit(disp=False)


def par(res, name):
    i = res.param_names.index(name)
    return float(np.asarray(res.params)[i]), float(np.asarray(res.bse)[i])


def sd_from_var(v, se_v):
    s = np.sqrt(v)
    return s, 0.5 / s * se_v


def wald_p(res, terms):
    R = np.zeros((len(terms), len(res.params)))
    for r, t in enumerate(terms):
        R[r, res.param_names.index(t)] = 1.0
    return float(res.wald_test(R, scalar=True).pvalue)


def table3(y):
    y = y.dropna()
    out = {}
    ima = sarimax(y, (0, 1, 1))
    ma1, se_ma1 = par(ima, "ma.L1")
    out["theta"] = (-ma1, se_ma1)                      # statsmodels sign: +ma.L1
    out["sigma_a"] = sd_from_var(*par(ima, "sigma2"))

    uc = UnobservedComponents(y, level="llevel").fit(disp=False)
    out["sigma_eps"] = sd_from_var(*par(uc, "sigma2.level"))
    out["sigma_eta"] = sd_from_var(*par(uc, "sigma2.irregular"))

    out["p_111"] = wald_p(sarimax(y, (1, 1, 1)), ["ar.L1"])
    out["p_14"] = wald_p(sarimax(y, (0, 1, 4)), ["ma.L2", "ma.L3", "ma.L4"])

    a101 = sarimax(y, (1, 0, 1), trend="n")
    out["phi"] = par(a101, "ar.L1")
    m, s = par(a101, "ma.L1")
    out["theta101"] = (-m, s)
    return out


r1, r2 = table3(pi.loc["1960Q1":"1983Q4"]), table3(pi.loc["1984Q1":"2004Q4"])
for k in r1:
    print(f"{k:10s}", r1[k], r2[k])

SW = {  # SW (2007) Table 3, GDP price index
    "theta": [(0.275, 0.085), (0.656, 0.088)],
    "sigma_a": [(1.261, 0.070), (0.753, 0.070)],
    "sigma_eps": [(0.914, 0.118), (0.259, 0.072)],
    "sigma_eta": [(0.662, 0.110), (0.610, 0.068)],
    "p_111": [0.42, 0.98],
    "p_14": [0.40, 0.13],
    "phi": [(0.987, 0.018), (0.989, 0.011)],
    "theta101": [(0.261, 0.102), (0.673, 0.084)],
}


def c(v):
    return f"{v[0]:.3f} ({v[1]:.3f})" if isinstance(v, tuple) else f"{v:.2f}"


def row(label, key):
    return f"{label} & {c(r1[key])} & {c(SW[key][0])} & {c(r2[key])} & {c(SW[key][1])}" + r" \\"


L = [r"\begin{table}[htbp]\centering",
     r"\caption{IMA(1,1) model of $\Delta\pi_t$ and its unobserved-components representation, GDP inflation: replication of \citet{stock2007has}, Table~3 (a)--(d)}",
     r"\label{tab:sw2007_table3_gdp}",
     r"\resizebox{\textwidth}{!}{%",
     r"\begin{tabular}{lcccc}", r"\toprule",
     r" & \multicolumn{2}{c}{1960Q1--1983Q4} & \multicolumn{2}{c}{1984Q1--2004Q4} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
     r" & Replication & SW (2007) & Replication & SW (2007) \\", r"\midrule",
     r"\multicolumn{5}{l}{\textit{(a) IMA(1,1) parameters: } $\Delta\pi_t=(1-\theta B)a_t$} \\",
     row(r"$\theta$", "theta"), row(r"$\sigma_a$", "sigma_a"), r"\addlinespace",
     r"\multicolumn{5}{l}{\textit{(b) UC parameters: } $\pi_t=\tau_t+\eta_t,\;\tau_t=\tau_{t-1}+\varepsilon_t$} \\",
     row(r"$\sigma_\varepsilon$", "sigma_eps"), row(r"$\sigma_\eta$", "sigma_eta"), r"\addlinespace",
     r"\multicolumn{5}{l}{\textit{(c) $p$-values of Wald tests of IMA(1,1) versus}} \\",
     row("ARIMA(1,1,1)", "p_111"), row("IMA(1,4)", "p_14"), r"\addlinespace",
     r"\multicolumn{5}{l}{\textit{(d) ARIMA(1,0,1): } $(1-\phi B)\pi_t=(1-\theta B)a_t$} \\",
     row(r"$\phi$", "phi"), row(r"$\theta$", "theta101"),
     r"\bottomrule", r"\end{tabular}}",
     r"\begin{minipage}{0.95\linewidth}\footnotesize\vspace{0.3em}",
     r"\textit{Notes:} Exact Gaussian maximum likelihood (Kalman filter); standard errors in parentheses, "
     r"those of $\sigma_a,\sigma_\varepsilon,\sigma_\eta$ by the delta method from the variance estimates. "
     r"Block (c): Wald tests of $\phi=0$ in ARIMA(1,1,1) and of $\theta_2=\theta_3=\theta_4=0$ in IMA(1,4). "
     r"Block (d) is estimated without a constant, as in the original. "
     r"Blocks (e) (stability tests) and (f) (variance decomposition) of the original table are not replicated. "
     r"Data: authors' \texttt{p\_gdp.q47}. Code: \texttt{code/stock2007\_2\_2.py}.",
     r"\end{minipage}", r"\end{table}"]
write_tex("stock2007_table3.tex", "\n".join(L))
