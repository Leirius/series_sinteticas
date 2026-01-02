import numpy as np
import pandas as pd

def ks_statistic(x: np.ndarray, y: np.ndarray) -> float:
    x = np.sort(x)
    y = np.sort(y)
    data_all = np.sort(np.concatenate([x, y]))
    cdf_x = np.searchsorted(x, data_all, side="right") / x.size
    cdf_y = np.searchsorted(y, data_all, side="right") / y.size
    return float(np.max(np.abs(cdf_x - cdf_y)))

def wasserstein_1d(x: np.ndarray, y: np.ndarray) -> float:
    x = np.sort(x)
    y = np.sort(y)
    n = min(len(x), len(y))
    return float(np.mean(np.abs(x[:n] - y[:n])))

def kurtosis_nonexcess(x: np.ndarray) -> float:
    x = x.astype(float)
    m = np.mean(x)
    s = np.std(x, ddof=1)
    if s < 1e-12:
        return 0.0
    return float(np.mean(((x - m) / s) ** 4))

def acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = x.astype(float)
    x = x - np.mean(x)
    denom = np.dot(x, x)
    if denom < 1e-18:
        return np.zeros(max_lag)
    out = np.zeros(max_lag)
    for lag in range(1, max_lag + 1):
        out[lag - 1] = np.dot(x[:-lag], x[lag:]) / denom
    return out

def evaluate_quality(r_real: np.ndarray, r_syn: np.ndarray, max_lag: int) -> dict:
    mu_r, mu_s = float(np.mean(r_real)), float(np.mean(r_syn))
    sd_r, sd_s = float(np.std(r_real, ddof=1)), float(np.std(r_syn, ddof=1))
    ks = ks_statistic(r_real, r_syn)
    w1 = wasserstein_1d(r_real, r_syn)
    kurt_r, kurt_s = kurtosis_nonexcess(r_real), kurtosis_nonexcess(r_syn)

    acf_r = acf(r_real, max_lag)
    acf_s = acf(r_syn,  max_lag)
    acf_rmse = float(np.sqrt(np.mean((acf_s - acf_r) ** 2)))

    acf2_r = acf(r_real**2, max_lag)
    acf2_s = acf(r_syn**2,  max_lag)
    acf2_rmse = float(np.sqrt(np.mean((acf2_s - acf2_r) ** 2)))

    # clustering proxy: promedio de primeros lags (hasta 10 o max_lag)
    k = min(10, max_lag)
    acf2_mean_r = float(np.mean(acf2_r[:k]))
    acf2_mean_s = float(np.mean(acf2_s[:k]))

    # tails proxy: eventos |r| > 3*sd_real
    if sd_r < 1e-12:
        tail_ratio = np.nan
    else:
        thr = 3.0 * sd_r
        p_r = float(np.mean(np.abs(r_real) > thr))
        p_s = float(np.mean(np.abs(r_syn)  > thr))
        tail_ratio = (p_s / p_r) if p_r > 1e-12 else np.nan

    return {
        "mu_real": mu_r, "mu_syn": mu_s,
        "std_real": sd_r, "std_syn": sd_s,
        "std_ratio": (sd_s / sd_r) if sd_r > 1e-12 else np.nan,
        "kurt_real": kurt_r, "kurt_syn": kurt_s,
        "ks": ks, "w1": w1,
        "acf_rmse": acf_rmse,
        "acf2_rmse": acf2_rmse,
        "acf2_mean_real": acf2_mean_r,
        "acf2_mean_syn": acf2_mean_s,
        "tail_ratio_3sigma": tail_ratio,
    }

def pass_quality(m: dict,
                 std_ratio_min: float, std_ratio_max: float,
                 ks_max: float, acf_rmse_max: float,
                 acf2_preserve_frac: float,
                 tail_ratio_min: float, tail_ratio_max: float) -> bool:
    std_ratio = m["std_ratio"]
    ks = m["ks"]
    acf_rmse = m["acf_rmse"]
    acf2_mr = m["acf2_mean_real"]
    acf2_ms = m["acf2_mean_syn"]
    tail_ratio = m["tail_ratio_3sigma"]

    if not (std_ratio_min <= std_ratio <= std_ratio_max):
        return False
    if ks > ks_max:
        return False
    if acf_rmse > acf_rmse_max:
        return False

    # si el real tiene clustering (acf2_mr>0), exigimos preservar fracción
    if acf2_mr > 0.0 and acf2_ms < acf2_preserve_frac * acf2_mr:
        return False

    if np.isfinite(tail_ratio):
        if not (tail_ratio_min <= tail_ratio <= tail_ratio_max):
            return False

    return True


def quality_report(r_real: np.ndarray, worlds_logret: np.ndarray, cfg) -> pd.DataFrame:
    rows = []
    for i in range(worlds_logret.shape[0]):
        m = evaluate_quality(r_real, worlds_logret[i], cfg.max_lag_acf)
        m["scenario"] = i + 1
        m["pass"] = pass_quality(
            m,
            std_ratio_min=cfg.std_ratio_min,
            std_ratio_max=cfg.std_ratio_max,
            ks_max=cfg.ks_max,
            acf_rmse_max=cfg.acf_rmse_max,
            acf2_preserve_frac=cfg.acf2_preserve_frac,
            tail_ratio_min=cfg.tail_ratio_min,
            tail_ratio_max=cfg.tail_ratio_max,
        )
        rows.append(m)
    return pd.DataFrame(rows).set_index("scenario")
