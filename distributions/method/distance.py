import numpy as np
from scipy.stats import wasserstein_distance
from typing import Optional




def median_heuristic_bandwidth(x: np.ndarray, y: np.ndarray) -> float:
    pooled = np.concatenate([x, y])
    if len(pooled) > 1000:
        pooled = np.choice(pooled, size=1000, replace=False)

    differences = np.abs(pooled[:, None] - pooled[None, :])
    positive = differences[differences > 0]

    if len(positive) == 0:
        return 1.0

    return float(np.median(positive))




def mmd_rbf_squared(
    x: np.ndarray,
    y: np.ndarray,
    bandwidth: Optional[float] = None,
    max_points: int = 800,
) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) > max_points:
        x = np.choice(x, size=max_points, replace=False)
    if len(y) > max_points:
        y = np.choice(y, size=max_points, replace=False)

    if bandwidth is None:
        bandwidth = median_heuristic_bandwidth(x, y)

    gamma = 1.0 / (2.0 * bandwidth**2)

    k_xx = np.exp(-gamma * (x[:, None] - x[None, :])**2)
    k_yy = np.exp(-gamma * (y[:, None] - y[None, :])**2)
    k_xy = np.exp(-gamma * (x[:, None] - y[None, :])**2)

    return float(k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean())




def empirical_distance(
    x: np.ndarray,
    y: np.ndarray,
    method: str = "wasserstein",
) -> float:
    if method == "wasserstein":
        return float(wasserstein_distance(x, y))
    if method == "mmd":
        return float(np.sqrt(max(mmd_rbf_squared(x, y), 0.0)))
    raise ValueError("method must be 'wasserstein' or 'mmd'")
