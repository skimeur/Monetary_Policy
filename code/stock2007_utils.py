# ============================================================
# Stock & Watson (2007, JMCB) "Why Has U.S. Inflation Become Harder to Forecast?"
# Shared helpers for the stock2007_*.py replication scripts.
#
# Conventions verified against the published tables (see each script):
#   - pi_t = 400 ln(P_t/P_{t-1}); Delta pi_t = pi_t - pi_{t-1}
#   - Direct h-step regressions use alpha(B) Delta pi_t starting at LAG 0
#     (Delta pi_t, ..., Delta pi_{t-r+1}), r in 0..4, chosen by AIC on a
#     common estimation sample (pre-1960 observations used for lags).
#   - Forecast errors are assigned to subsamples by forecast ORIGIN t.
#   - Largest-AR-root CI: ADF t-stat with constant and 4 lags (pre-sample
#     observations used for the lags), inverted with Stock (1991)
#     local-to-unity asymptotics.
#   - UC-SV: nu_t ~ N(0, gamma I_2) with gamma = 0.2 a VARIANCE, i.e. the
#     log-variance random walks have innovation s.d. sqrt(0.2).
# ============================================================

import os
import re
import numpy as np
import pandas as pd
import statsmodels.api as sm

# Repository root (parent of code/); data are expected in <root>/data/,
# tables are written to <root>/output/, figures to <root>/fig/.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
MISSING_SENTINEL = 1.0e32
GAMMA = 0.2                    # SW (2007) eq. (10)-(11): Var(nu) = gamma
GAMMA_SD = float(np.sqrt(GAMMA))


# ------------------------------------------------------------
# Data
# ------------------------------------------------------------
def read_q47(name: str) -> pd.Series:
    """Read a Stock-Watson .q47 file (one column, 1947Q1-2004Q4, 1e32 = missing)."""
    with open(os.path.join(ROOT, "data", name), "r", errors="ignore") as f:
        txt = f.read()
    nums = re.findall(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+(?:[eE][-+]?\d+)?", txt)
    arr = np.array([float(x) for x in nums], dtype=float)
    arr[arr >= 0.99 * MISSING_SENTINEL] = np.nan
    s = pd.Series(arr)
    s.index = pd.period_range("1947Q1", periods=len(arr), freq="Q")
    return s


def load_fred_gdpdef() -> pd.Series:
    """FRED GDPDEF from its first observation (1947Q1), so pre-1960 lags exist."""
    import pandas_datareader.data as web
    P = web.DataReader("GDPDEF", "fred", start=pd.Timestamp("1947-01-01"))
    P.index = P.index.to_period("Q")
    return P["GDPDEF"].rename("P_gdp")


def inflation(P: pd.Series) -> pd.Series:
    return 400.0 * np.log(P / P.shift(1))


# ------------------------------------------------------------
# Table 2: autocorrelations and Stock (1991) CI
# ------------------------------------------------------------
def acf_with_se(x: pd.Series, nlags: int = 8):
    """Sample autocorrelations with Bartlett standard errors (matches SW Table 2)."""
    z = x.dropna().to_numpy()
    T = len(z)
    r = np.array([np.corrcoef(z[k:], z[:-k])[0, 1] for k in range(1, nlags + 1)])
    se = np.array([np.sqrt((1.0 + 2.0 * np.sum(r[:k - 1] ** 2)) / T) for k in range(1, nlags + 1)])
    return r, se, np.abs(r) > 1.96 * se, T


def adf_t_presample(pi: pd.Series, start: str, end: str, k: int = 4):
    """ADF t-stat (constant, k lagged differences); dependent variable dated
    start..end, lags may use observations before `start`."""
    d = pd.DataFrame({"dy": pi.diff(), "ylag": pi.shift(1)})
    for j in range(1, k + 1):
        d[f"dlag{j}"] = pi.diff().shift(j)
    d = sm.add_constant(d.loc[start:end]).dropna()
    res = sm.OLS(d["dy"], d.drop(columns="dy")).fit()
    return float(res.tvalues["ylag"]), int(len(d))


_DF_QUANT_CACHE = {}


def df_t_quantiles_local_to_unity(c_grid, T_sim=500, nrep=4000, seed=0):
    """5% and 95% quantiles of the Dickey-Fuller t-stat (constant) when
    rho = 1 + c/T, approximating Stock's (1991) asymptotic distribution."""
    key = (tuple(np.round(c_grid, 6)), T_sim, nrep, seed)
    if key in _DF_QUANT_CACHE:
        return _DF_QUANT_CACHE[key]
    rng = np.random.default_rng(seed)
    E = rng.standard_normal((nrep, T_sim))
    Q = np.empty((len(c_grid), 2))
    for i, c in enumerate(c_grid):
        rho = 1.0 + c / T_sim
        y = np.zeros((nrep, T_sim))
        for t in range(1, T_sim):
            y[:, t] = rho * y[:, t - 1] + E[:, t]
        x, dy = y[:, :-1], np.diff(y, axis=1)
        xm = x - x.mean(1, keepdims=True)
        b = (xm * dy).sum(1) / (xm ** 2).sum(1)
        a = dy.mean(1) - b * x.mean(1)
        e = dy - a[:, None] - b[:, None] * x
        s2 = (e ** 2).sum(1) / (T_sim - 3)
        Q[i] = np.quantile(b / np.sqrt(s2 / (xm ** 2).sum(1)), [0.05, 0.95])
    _DF_QUANT_CACHE[key] = Q
    return Q


def stock91_ci(pi: pd.Series, start: str, end: str, k: int = 4):
    """90% CI for the largest AR root by inverting the ADF t-stat
    (Stock 1991). Returns (lo, hi, t_stat, T, lo_truncated, hi_truncated)."""
    t_obs, T = adf_t_presample(pi, start, end, k)
    c_grid = np.arange(-150.0, 15.0001, 0.1)
    Q = df_t_quantiles_local_to_unity(c_grid)
    ok = (Q[:, 0] <= t_obs) & (t_obs <= Q[:, 1])
    c_in = c_grid[ok]
    lo, hi = 1 + c_in.min() / T, 1 + c_in.max() / T
    return lo, hi, t_obs, T, bool(c_in.min() <= c_grid[0]), bool(c_in.max() >= c_grid[-1])


def fmt_ci(lo, hi, lo_tr=False, hi_tr=False):
    return (r"$<$" if lo_tr else "") + f"{lo:.3f}--{hi:.3f}" + (r"$+$" if hi_tr else "")


# ------------------------------------------------------------
# Direct multistep AR / ADL forecasts (Tables 1 and 4)
# ------------------------------------------------------------
def lag_cols(x: pd.Series, r: int, prefix: str) -> dict:
    """Lags 0..r-1: x_t, x_{t-1}, ..., x_{t-r+1}  (SW: alpha(B) x_t)."""
    return {f"{prefix}{j}": x.shift(j) for j in range(r)}


def direct_aic_forecast(pi, t, h, blocks, fixed=None, est_start="1960Q1", max_lag=4):
    """
    Direct forecast of pi^h_{t+h}:
        pi^h_{s+h} - pi_s = mu + sum_b  beta_b(B) x_{b,s}  [+ fixed regressors]
    `blocks`: dict name -> series, each with lag length chosen by AIC
    independently in 0..max_lag (all combinations). The estimation sample is
    est_start..t-h and is held FIXED across lag lengths (lags reach back
    before est_start), so AIC values are comparable.
    """
    y = pi.rolling(h).mean().shift(-h) - pi
    est_end = t - h
    names = list(blocks)
    grids = np.array(np.meshgrid(*[range(max_lag + 1)] * len(names))).T.reshape(-1, len(names)) \
        if names else np.zeros((1, 0), int)
    best = (np.inf, None, None)
    for combo in grids:
        cols = {}
        for nm, r in zip(names, combo):
            cols.update(lag_cols(blocks[nm], int(r), nm))
        if fixed:
            cols.update(fixed)
        X = sm.add_constant(pd.DataFrame(cols, index=pi.index), has_constant="add")
        Z = pd.concat([y.rename("y"), X], axis=1).loc[est_start:est_end]
        if Z.isna().any().any():
            raise ValueError(f"Missing data in estimation sample at t={t}, h={h}")
        res = sm.OLS(Z["y"], Z.drop(columns="y")).fit()
        if res.aic < best[0]:
            best = (res.aic, res, X)
    _, res, X = best
    return float(pi.loc[t] + (res.params * X.loc[t, res.params.index]).sum())


# ------------------------------------------------------------
# UC-SV model (Stan)
# ------------------------------------------------------------
UCSV_STAN = r"""
// Stock-Watson (2007) UC-SV model.
//   pi_t = tau_t + eta_t,   eta_t ~ N(0, exp(h_eta_t))
//   tau_t = tau_{t-1} + eps_t, eps_t ~ N(0, exp(h_eps_t))
//   h_t = h_{t-1} + nu_t,   nu_t ~ N(0, gamma)  => s.d. gamma_sd = sqrt(gamma)
// All three random walks are non-centred for sampling efficiency.
data {
  int<lower=1> T;
  vector[T] y;
  real<lower=0> gamma_sd;
}
parameters {
  real h_eps0;
  real h_eta0;
  vector[T-1] z_eps;
  vector[T-1] z_eta;
  real tau0;
  vector[T-1] z_tau;
}
transformed parameters {
  vector[T] h_eps;
  vector[T] h_eta;
  vector[T] tau;
  h_eps[1] = h_eps0;
  h_eta[1] = h_eta0;
  for (t in 2:T) {
    h_eps[t] = h_eps[t-1] + gamma_sd * z_eps[t-1];
    h_eta[t] = h_eta[t-1] + gamma_sd * z_eta[t-1];
  }
  tau[1] = tau0;
  for (t in 2:T)
    tau[t] = tau[t-1] + exp(0.5 * h_eps[t]) * z_tau[t-1];
}
model {
  h_eps0 ~ normal(0, 10);
  h_eta0 ~ normal(0, 10);
  z_eps ~ std_normal();
  z_eta ~ std_normal();
  tau0 ~ normal(0, 10);
  z_tau ~ std_normal();
  y ~ normal(tau, exp(0.5 * h_eta));
}
generated quantities {
  vector[T] sigma_eps = exp(0.5 * h_eps);
  vector[T] sigma_eta = exp(0.5 * h_eta);
  vector[T] theta;
  for (t in 1:T) {
    real q = exp(h_eta[t]) / (exp(h_eps[t]) + 2 * exp(h_eta[t]));
    theta[t] = (1 - sqrt(fmax(0, 1 - 4 * square(q)))) / (2 * q);
  }
}
"""


def ucsv_model():
    from cmdstanpy import CmdStanModel
    os.makedirs(os.path.join(ROOT, "stan"), exist_ok=True)
    path = os.path.join(ROOT, "stan", "sw2007_ucsv.stan")
    if not os.path.exists(path) or open(path).read() != UCSV_STAN:
        with open(path, "w") as f:
            f.write(UCSV_STAN)
    return CmdStanModel(stan_file=path)


def ucsv_fit(model, y, chains=4, warmup=1000, samples=1000, seed=12345, show_progress=False):
    return model.sample(
        data={"T": len(y), "y": np.asarray(y, float), "gamma_sd": GAMMA_SD},
        chains=chains, parallel_chains=chains, iter_warmup=warmup, iter_sampling=samples,
        seed=seed, adapt_delta=0.95, max_treedepth=12, show_progress=show_progress,
    )


def ucsv_tau_last(model, y, cache_path=None, **kw):
    """Posterior mean of tau_T from data through T (= filtered tau_{T|T})."""
    if cache_path and os.path.exists(cache_path):
        return float(np.load(cache_path)[0])
    fit = ucsv_fit(model, y, **kw)
    val = float(fit.stan_variable("tau")[:, -1].mean())
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.save(cache_path, np.array([val]))
    return val


# ------------------------------------------------------------
# LaTeX helpers
# ------------------------------------------------------------
def f2(x, nd=2):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def write_tex(name: str, tex: str):
    os.makedirs(os.path.join(ROOT, "output"), exist_ok=True)
    path = os.path.join(ROOT, "output", name)
    with open(path, "w") as f:
        f.write(tex + "\n")
    print(f"[saved] {path}")
