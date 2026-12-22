"""Doğrusal trend, mevsim harmonikleri ve AR(1) düzeltmeli hata payı."""

import numpy as np
from scipy import stats


def design(tyear, months, seasonal=True, t0=2010.0):
    """Sütunlar: sabit, doğrusal trend, (yıllık + yarıyıllık harmonikler)."""
    cols = [np.ones_like(tyear, dtype=float), tyear - t0]
    if seasonal:
        w = 2 * np.pi * (np.asarray(months) - 1) / 12
        cols += [np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)]
    return np.column_stack(cols)


def trend_ar1(Y, tyear, months, seasonal=True):
    """
    Y: (T, N) metre, NaN içermemeli. Her sütun için trend (mm/yıl) ve AR(1) düzeltmeli hata.
    n_eff = n (1-r1)/(1+r1);  se = se_naive * sqrt(n/n_eff);  CI = t(n_eff-p) * se
    """
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    X = design(tyear, months, seasonal)
    n, p = X.shape
    B = np.linalg.lstsq(X, Y, rcond=None)[0]
    E = Y - X @ B
    sig2 = (E**2).sum(0) / (n - p)
    se_naive = np.sqrt(sig2 * np.linalg.inv(X.T @ X)[1, 1])
    r1 = np.clip((E[1:] * E[:-1]).sum(0) / (E**2).sum(0), 0.0, 0.99)
    neff = n * (1 - r1) / (1 + r1)
    se = se_naive * np.sqrt(n / neff)
    crit = stats.t.ppf(0.975, np.maximum(neff - p, 2))
    return dict(slope=B[1] * 1e3, se=se * 1e3, se_naive=se_naive * 1e3, ci=crit * se * 1e3, r1=r1, neff=neff)
