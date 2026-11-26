# ============================================================
# Stock & Watson (2007, JMCB) — Section 4 / Table 4 (subset)
# Univariate forecasts of GDP inflation, relative MSFEs vs recursive AR(AIC)
#
#   AR(AIC)  direct, recursive from 1960Q1, alpha(B) Dpi_t with lags 0..4 by AIC
#   AO       pi^4_t for all h
#   UC-SV    gamma = 0.2 (variance), fitted on 1960Q1..t; forecast = E[tau_t | data_t]
#   MA(1)    fixed-theta IMA(1,1), theta = 0.25 and 0.65 (iterated forecasts)
# h = 1, 2, 4, 8; origins from 1970Q1; target pi^h_{t+h}.
#
# Default: authors' p_gdp.q47, origins split by ORIGIN date into
#          1970Q1–1983Q4 and 1984Q1–2004Q4, with SW Table 4 side by side.
# --fred:  FRED GDPDEF through the latest quarter, errors pooled by horizon.
#
# Implementation notes:
#   - errors are assigned to subsamples by ORIGIN date, as in SW (dating by
#     target date, origin + h, changes the h = 8 results markedly);
#   - AIC compares lag lengths on a common sample, using pre-1960 lags;
#   - the SW UC-SV row is the CORRECTED one from the authors' erratum
#     (JMCB 39(7), Oct. 2007), not the originally published row.
# UC-SV values are cached per origin in cache_ucsv_v2[_fred]/ (delete to refit).
# ============================================================

import os
import sys
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from stock2007_utils import (ROOT, read_q47, load_fred_gdpdef, inflation, direct_aic_forecast,
                             ucsv_model, ucsv_tau_last, write_tex, f2)

warnings.filterwarnings("ignore")
os.chdir(ROOT)

H = (1, 2, 4, 8)
TRAIN_START = pd.Period("1960Q1", freq="Q")
OOS_START = pd.Period("1970Q1", freq="Q")
MODELS = ["AR_AIC", "AO", "UCSV", "IMA025", "IMA065"]


def ima_fixed_theta(pi_train: pd.Series, h: int, theta_sw: float) -> float:
    """IMA(1,1) with MA fixed at theta (statsmodels sign: ma.L1 = -theta);
    returns the average of the iterated forecasts of pi_{t+1..t+h}."""
    mod = SARIMAX(pi_train.values, order=(0, 1, 1), trend="n",
                  enforce_stationarity=False, enforce_invertibility=False)
    res = mod.fit_constrained({"ma.L1": -theta_sw}, disp=False)
    return float(np.mean(res.get_forecast(steps=h).predicted_mean))


def run(pi: pd.Series, last: pd.Period, cache_dir: str) -> pd.DataFrame:
    pi4 = pi.rolling(4).mean()
    dpi = pi.diff()
    model = ucsv_model()
    origins = pd.period_range(OOS_START, last - 1, freq="Q")

    ucsv = {}
    for i, t in enumerate(origins):
        y = pi.loc[TRAIN_START:t].values
        ucsv[t] = ucsv_tau_last(model, y, cache_path=os.path.join(cache_dir, f"tau_{t}.npy"),
                                chains=4, warmup=500, samples=500)
        if i % 10 == 0:
            print(f"UC-SV origin {t} ({i + 1}/{len(origins)})", flush=True)

    rows = []
    for h in H:
        pih = pi.rolling(h).mean()
        for t in origins:
            if t + h > last:
                continue
            train = pi.loc[TRAIN_START:t]
            rows.append(dict(
                t=t, h=h, actual=float(pih.loc[t + h]),
                AR_AIC=direct_aic_forecast(pi, t, h, {"dpi": dpi}),
                AO=float(pi4.loc[t]),
                UCSV=ucsv[t],
                IMA025=ima_fixed_theta(train, h, 0.25),
                IMA065=ima_fixed_theta(train, h, 0.65),
            ))
        print(f"h={h} done", flush=True)
    fc = pd.DataFrame(rows)
    for m in MODELS:
        fc[f"se_{m}"] = (fc[m] - fc["actual"]) ** 2
    return fc


def rel_msfe(fc: pd.DataFrame, by) -> pd.DataFrame:
    g = fc.groupby(by)[[f"se_{m}" for m in MODELS]].mean()
    rel = g.div(g["se_AR_AIC"], axis=0)
    rel.columns = MODELS
    rel["RMSFE_AR"] = np.sqrt(g["se_AR_AIC"])
    rel["n"] = fc.groupby(by).size()
    return rel


LABELS = {"AO": "AO", "UCSV": r"UC-SV, $\gamma=0.2$",
          "IMA025": r"MA(1), $\theta=0.25$", "IMA065": r"MA(1), $\theta=0.65$"}


def table_original(rel: pd.DataFrame) -> str:
    SW = {  # SW (2007) Table 4 (AO and AR RMSFE: Table 1); 70-83 h=1,2,4,8 | 84-04
            # UC-SV row: CORRECTED values from the erratum (JMCB 39(7), Oct. 2007);
            # the published row 0.77 0.79 0.82 0.88 | 0.96 0.94 0.90 0.83 had a coding error.
        "RMSFE_AR": [1.72, 1.75, 1.89, 2.38, 0.78, 0.68, 0.62, 0.73],
        "AO": [1.95, 1.57, 1.06, 1.00, 1.22, 1.10, 0.89, 0.84],
        "UCSV": [0.81, 0.84, 0.87, 0.87, 1.01, 1.02, 0.97, 0.88],
        "IMA025": [0.79, 0.80, 0.82, 0.87, 1.05, 1.11, 1.05, 0.93],
        "IMA065": [0.97, 0.94, 0.96, 0.90, 0.90, 0.87, 0.89, 0.82],
    }
    keys = [(p, h) for p in ("70-83", "84-04") for h in H]
    L = [r"\begin{table}[htbp]\centering",
         r"\caption{Univariate forecasts of GDP inflation, MSFEs relative to AR(AIC): replication of \citet{stock2007has}, Table~4 (subset)}",
         r"\label{tab:sw2007_table4}",
         r"\resizebox{\textwidth}{!}{%",
         r"\begin{tabular}{ll*{8}{c}}", r"\toprule",
         r" & & \multicolumn{4}{c}{1970Q1--1983Q4} & \multicolumn{4}{c}{1984Q1--2004Q4} \\",
         r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
         r" & & $h=1$ & $h=2$ & $h=4$ & $h=8$ & $h=1$ & $h=2$ & $h=4$ & $h=8$ \\", r"\midrule"]
    for k in ["RMSFE_AR", "AO", "UCSV", "IMA025", "IMA065"]:
        lab = "AR(AIC) RMSFE" if k == "RMSFE_AR" else LABELS[k]
        L.append(lab + r" & Replication & " + " & ".join(f2(rel.loc[kk, k]) for kk in keys) + r" \\")
        L.append(r" & SW (2007) & " + " & ".join(f2(v) for v in SW[k]) + r" \\")
        L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}}",
          r"\begin{minipage}{0.95\linewidth}\footnotesize\vspace{0.3em}",
          r"\textit{Notes:} Entries are MSFEs relative to the recursive direct AR(AIC) forecast; first row is the AR(AIC) RMSFE. "
          r"Forecast origins from 1970Q1, split by origin date. UC-SV: posterior mean of $\tau_t$ from the model fitted to "
          r"1960Q1 through $t$ (Stan, four chains of 500 draws after 500 warm-up), with $\operatorname{Var}(\nu_t)=\gamma=0.2$. "
          r"As SW stress, UC-SV and the fixed-$\theta$ MA(1) are not pseudo out-of-sample: $\gamma$ and $\theta$ are calibrated "
          r"on the full sample. The published UC-SV row is the corrected one from the authors' erratum (JMCB 39(7), 2007). "
          r"SW's bootstrap standard errors are not reproduced. "
          r"Data: authors' \texttt{p\_gdp.q47}. Code: \texttt{code/stock2007\_4\_1.py}.",
          r"\end{minipage}", r"\end{table}"]
    return "\n".join(L)


def table_fred(rel: pd.DataFrame, first: str, last: str) -> str:
    L = [r"\begin{table}[htbp]\centering",
         rf"\caption{{Univariate forecasts of GDP inflation, FRED GDPDEF, forecast origins {first}--{last}: MSFEs relative to AR(AIC)}}",
         r"\label{tab:sw2007_table4_fred}",
         r"\begin{tabular}{lccccc}", r"\toprule",
         r" & AR(AIC) RMSFE & AO & UC-SV, $\gamma=0.2$ & MA(1), $\theta=0.25$ & MA(1), $\theta=0.65$ \\", r"\midrule"]
    for h in H:
        r = rel.loc[h]
        L.append(rf"$h={h}$ & {f2(r.RMSFE_AR)} & {f2(r.AO)} & {f2(r.UCSV)} & {f2(r.IMA025)} & {f2(r.IMA065)}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\begin{minipage}{0.95\linewidth}\footnotesize\vspace{0.3em}",
          r"\textit{Notes:} As Table~\ref{tab:sw2007_table4}, with FRED GDPDEF (1947Q1 onward for lags; estimation from 1960Q1) "
          r"and all forecast errors pooled. Code: \texttt{code/stock2007\_4\_1.py --fred}.",
          r"\end{minipage}", r"\end{table}"]
    return "\n".join(L)


if __name__ == "__main__":
    FRED = "--fred" in sys.argv
    if FRED:
        pi = inflation(load_fred_gdpdef()).dropna()
        last = pi.index.max()
        fc = run(pi, last, "cache_ucsv_v2_fred")
        fc.to_csv("output/stock2007_table4_forecasts_fred.csv", index=False)
        rel = rel_msfe(fc, "h")
        print(rel.round(3))
        write_tex("stock2007_table4_fred.tex", table_fred(rel, str(OOS_START), str(last - 1)))
    else:
        pi = inflation(read_q47("p_gdp.q47"))
        last = pd.Period("2004Q4", freq="Q")
        fc = run(pi, last, "cache_ucsv_v2")
        fc["period"] = np.where(fc["t"] <= pd.Period("1983Q4", freq="Q"), "70-83", "84-04")
        fc.to_csv("output/stock2007_table4_forecasts.csv", index=False)
        rel = rel_msfe(fc, ["period", "h"])
        print(rel.round(3))
        write_tex("stock2007_table4.tex", table_original(rel))
