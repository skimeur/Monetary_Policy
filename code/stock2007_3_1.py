# ============================================================
# Stock & Watson (2007, JMCB) — UC-SV model, Section 3 / Figure 2
#   pi_t = tau_t + eta_t,  tau_t = tau_{t-1} + eps_t
#   ln s2_eta,t and ln s2_eps,t random walks, nu_t ~ N(0, gamma I_2), gamma = 0.2
# Posterior median and 16.5% / 83.5% quantiles (as in SW Figure 2) of
# sigma_eps,t, sigma_eta,t and the implied IMA(1,1) coefficient theta_t.
# Sample: 1953Q1–2004Q4 (authors' p_gdp.q47).
#
# gamma = 0.2 is read as the VARIANCE of nu_t (SW eq. 10-11: N(0, gamma I)),
# so the log-variance innovation s.d. is sqrt(0.2) = 0.447. (With s.d. 0.2
# instead, theta_t ends at 0.70 rather than 0.83 in 2004Q4.)
# Caveat: the SW erratum (JMCB 39(7), Oct. 2007) reports a coding error in
# their UC-SV program affecting Figures 2-4, so the published text describing
# Figure 2 (theta "approximately 0.85" at the end) refers to the erroneous
# figure; the corrected figures are on M. Watson's website.
#
# Usage: python stock2007_3_1.py            (authors' data, 1953Q1–2004Q4)
#        python stock2007_3_1.py --fred     (FRED GDPDEF, 1953Q1–latest)
# ============================================================

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stock2007_utils import ROOT, read_q47, load_fred_gdpdef, inflation, ucsv_model, ucsv_fit

os.chdir(ROOT)
FRED = "--fred" in sys.argv

if FRED:
    pi = inflation(load_fred_gdpdef()).loc["1953Q1":].dropna()
    tag = "_fred"
else:
    pi = inflation(read_q47("p_gdp.q47")).loc["1953Q1":"2004Q4"].dropna()
    tag = ""
print(f"Sample: {pi.index[0]}–{pi.index[-1]} (T={len(pi)})")

fit = ucsv_fit(ucsv_model(), pi.values, chains=4, warmup=2000, samples=2000, show_progress=False)
print(fit.diagnose())
summ = fit.summary()
rhat_col = [c for c in summ.columns if c.lower().startswith("r_hat")][0]
print("max R-hat (tau, sigma_eps, sigma_eta):",
      summ.loc[summ.index.str.match(r"(tau|sigma_eps|sigma_eta)\["), rhat_col].max().round(3))

x = pi.index.to_timestamp(how="end")
qs = (0.165, 0.5, 0.835)
bands = {v: np.quantile(fit.stan_variable(v), qs, axis=0) for v in ("sigma_eps", "sigma_eta", "theta")}

out = pd.DataFrame({f"{v}_{q}": bands[v][i] for v in bands for i, q in enumerate(("q165", "q50", "q835"))},
                   index=pi.index.astype(str))
out.to_csv(f"output/stock2007_ucsv_bands{tag}.csv")

titles = {"sigma_eps": r"(a) $\sigma_{\varepsilon,t}$, permanent innovation",
          "sigma_eta": r"(b) $\sigma_{\eta,t}$, transitory innovation",
          "theta": r"(c) implied IMA(1,1) coefficient $\theta_t$"}
fig, axes = plt.subplots(3, 1, figsize=(7, 9), sharex=True)
for ax, v in zip(axes, titles):
    lo, med, hi = bands[v]
    ax.plot(x, med, color="#1f4e79", lw=1.6, label="median")
    ax.plot(x, lo, color="#1f4e79", lw=0.8, ls="--", label="16.5% / 83.5%")
    ax.plot(x, hi, color="#1f4e79", lw=0.8, ls="--")
    ax.set_title(titles[v], fontsize=10, loc="left")
    ax.grid(alpha=0.3)
    ax.set_ylim(bottom=0)
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
os.makedirs("fig", exist_ok=True)
fig.savefig(f"fig/stock2007_ucsv{tag}.pdf")
print(f"[saved] fig/stock2007_ucsv{tag}.pdf")

for d in ["1960Q1", "1975Q1", "1983Q4", "1990Q1", "2004Q4"] + ([str(pi.index[-1])] if FRED else []):
    i = list(pi.index.astype(str)).index(d)
    print(f"{d}: sigma_eps={bands['sigma_eps'][1][i]:.2f} sigma_eta={bands['sigma_eta'][1][i]:.2f} "
          f"theta={bands['theta'][1][i]:.2f}")
