"""Tahmin deneylerinin ortak parçaları: trend + mevsim tabanı, AR modeli ve eşli blok bootstrap."""

import numpy as np

from karadeniz.trend import design

HORIZONS = (1, 3, 6, 12)


def fit_base(Y, tyear, months, train_n, trend=True, season=True):
    """Yalnızca ilk `train_n` aydan hesaplanan taban; tüm aylar için (T, N) döner."""
    X = design(tyear, months)
    keep = [0] + ([1] if trend else []) + ([2, 3, 4, 5] if season else [])
    X = X[:, keep]
    return X @ np.linalg.lstsq(X[:train_n], Y[:train_n], rcond=None)[0]


def ar_predict(R, origins, train_n, h, order=2, pooled=False):
    """`origins` aylarından h ay sonrasının kalıntısı. Katsayılar hedefi eğitim döneminde kalan örneklerden gelir.

    pooled=True ise bütün hücreler tek katsayı takımını paylaşır.
    """
    t = np.arange(order - 1, train_n - h)
    F = np.stack([R[t - k] for k in range(order)], -1).transpose(1, 0, 2)  # (N, örnek, order)
    A = F.transpose(0, 2, 1) @ F
    b = (F.transpose(0, 2, 1) @ R[t + h].T[..., None])[..., 0]
    if pooled:
        A, b = A.sum(0, keepdims=True), b.sum(0, keepdims=True)
    C = np.linalg.solve(A, b[..., None])[..., 0]  # (N veya 1, order)
    return sum(R[origins - k] * C[:, k] for k in range(order))


def block_bootstrap(mse_ref, mse_new, block=12, n=5000, seed=0):
    """RMSE'deki azalma (%), %95 aralığıyla. Pozitif: yeni yöntem referanstan iyi.

    Girdiler aynı aylara ait aylık ortalama kare hatalardır. Aylar 12'lik bloklar hâlinde yeniden örneklenir,
    böylece ardışık ayların benzerliği hesaba katılır.
    """
    a, b = np.asarray(mse_ref, float), np.asarray(mse_new, float)
    L = len(a)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, L, (n, -(-L // block)))
    i = ((starts[..., None] + np.arange(block)).reshape(n, -1)[:, :L]) % L
    gain = 100 * (1 - np.sqrt(b[i].mean(1) / a[i].mean(1)))
    lo, hi = np.percentile(gain, [2.5, 97.5])
    return 100 * (1 - np.sqrt(b.mean() / a.mean())), lo, hi
