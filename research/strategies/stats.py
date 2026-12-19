"""Scores for a daily return series, and the correction for having tried many.

The headline number is the *appraisal ratio*: the monthly return left over after
taking out what the same amount of plain SPY exposure would have earned, divided
by how much that leftover wobbles. A strategy that only holds less stock than SPY
in a falling market, and more in a rising one by luck, scores near zero here.

`deflated_sharpe` (Bailey and Lopez de Prado, 2014) asks how likely the best
ratio is to be above zero once the number of configurations tried is counted.
"""

import math

import numpy as np
import pandas as pd
from scipy import stats as st

EULER = 0.5772156649015329


def monthly(daily):
    """Compound a daily return Series into calendar-month returns."""
    return (1 + daily).groupby([daily.index.year, daily.index.month]).prod() - 1


def nw_se(x, lags):
    """Newey-West standard error of the mean of x."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    d = x - x.mean()
    var = d @ d / n
    for k in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    return math.sqrt(var / n) if var > 0 else float("nan")


def score(daily, cash_daily, spy_daily, lags=3):
    """Monthly statistics of a strategy against cash and SPY."""
    idx = daily.index
    s = monthly(daily)
    c = monthly(cash_daily.reindex(idx).fillna(0.0))
    m = monthly(spy_daily.reindex(idx).fillna(0.0))
    ex, mx = (s - c).to_numpy(), (m - c).to_numpy()
    n = len(ex)
    if n < 24:
        return {"n_months": n}
    beta = float(np.cov(ex, mx, ddof=1)[0, 1] / np.var(mx, ddof=1))
    resid = ex - beta * mx  # alpha plus noise, month by month
    alpha = resid.mean()
    se = nw_se(resid, lags)
    wealth = (1 + daily).cumprod()
    years = n / 12
    sd_ex = ex.std(ddof=1)
    return {
        "n_months": n,
        "cagr": float(wealth.iloc[-1] ** (1 / years) - 1),
        "spy_cagr": float((1 + spy_daily.reindex(idx).fillna(0)).prod() ** (1 / years) - 1),
        "vol": float(daily.std() * math.sqrt(252)),
        "sharpe": float(ex.mean() / sd_ex * math.sqrt(12)) if sd_ex > 0 else float("nan"),
        "beta": beta,
        "alpha_ann": float(alpha * 12),
        "alpha_t": float(alpha / se) if se > 0 else float("nan"),
        "appraisal_m": float(alpha / resid.std(ddof=1)) if resid.std(ddof=1) > 0 else float("nan"),
        "skew": float(st.skew(resid)),
        "kurt": float(st.kurtosis(resid, fisher=False)),
        "max_dd": float((wealth / wealth.cummax() - 1).min()),
    }


def expected_max_sr(n_trials, sr_var):
    """Expected largest of n_trials Sharpe ratios that are all truly zero."""
    if n_trials < 2:
        return 0.0
    z1 = st.norm.ppf(1 - 1 / n_trials)
    z2 = st.norm.ppf(1 - 1 / (n_trials * math.e))
    return math.sqrt(sr_var) * ((1 - EULER) * z1 + EULER * z2)


def psr(sr, sr0, n_obs, skew, kurt):
    """Probability the true per-period ratio exceeds sr0 (Bailey and Lopez de Prado)."""
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    if denom <= 0 or n_obs < 3:
        return float("nan")
    return float(st.norm.cdf((sr - sr0) * math.sqrt(n_obs - 1) / math.sqrt(denom)))


def deflated_sharpe(sr, n_obs, skew, kurt, all_srs, n_eff=None):
    """PSR against the best ratio expected from luck alone among the trials."""
    all_srs = np.asarray([x for x in all_srs if np.isfinite(x)])
    n = n_eff if n_eff is not None else len(all_srs)
    sr0 = expected_max_sr(n, all_srs.var(ddof=1)) if len(all_srs) > 1 else 0.0
    return psr(sr, sr0, n_obs, skew, kurt), sr0


def effective_trials(return_matrix, share=0.95):
    """Rough count of independent trials: principal components needed to explain
    `share` of the variance of the trials' monthly returns."""
    x = pd.DataFrame(return_matrix).dropna()
    x = (x - x.mean()) / x.std(ddof=1).replace(0, np.nan)
    x = x.dropna(axis=1)
    if x.shape[1] < 2:
        return x.shape[1]
    eig = np.linalg.eigvalsh(np.corrcoef(x.to_numpy().T))[::-1]
    eig = np.clip(eig, 0, None)
    return int(np.searchsorted(np.cumsum(eig) / eig.sum(), share) + 1)


def alpha_daily(daily, cash_daily, bench_daily, lags=5):
    """(annual alpha, Newey-West t) from a regression on daily excess returns. Daily rules
    that switch in and out within a month hide market exposure from a monthly regression."""
    idx = daily.index
    c = cash_daily.reindex(idx).fillna(0.0).to_numpy()
    y = daily.to_numpy() - c
    x = bench_daily.reindex(idx).fillna(0.0).to_numpy() - c
    beta = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)
    resid = y - beta * x
    se = nw_se(resid, lags)
    return float(resid.mean() * 252), float(resid.mean() / se) if se > 0 else float("nan")


def alpha_two_factor(daily, cash_daily, bench_daily, bond_daily, lags=3):
    """(annual alpha, Newey-West t) of monthly excess returns on the benchmark and a bond
    fund together, so that simply holding bonds earns no alpha."""
    idx = daily.index
    c = monthly(cash_daily.reindex(idx).fillna(0.0))
    y = (monthly(daily) - c).to_numpy()
    x = np.column_stack([np.ones(len(y)),
                         (monthly(bench_daily.reindex(idx).fillna(0.0)) - c).to_numpy(),
                         (monthly(bond_daily.reindex(idx).fillna(0.0)) - c).to_numpy()])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x[:, 1:] @ coef[1:]
    se = nw_se(resid, lags)
    return float(coef[0] * 12), float(resid.mean() / se) if se > 0 else float("nan")


def holm(pvalues, alpha=0.05):
    """Holm step-down: which hypotheses are rejected, in the original order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    reject = np.zeros(len(p), dtype=bool)
    for rank, i in enumerate(order):
        if p[i] <= alpha / (len(p) - rank):
            reject[i] = True
        else:
            break
    return reject
