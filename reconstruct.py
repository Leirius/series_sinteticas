import numpy as np
import pandas as pd

def logret_from_close(close: np.ndarray) -> np.ndarray:
    close = close.astype(float)
    if np.any(close <= 0):
        raise ValueError("Hay Close <= 0. Revisa datos.")
    logc = np.log(close)
    return np.diff(logc, prepend=logc[0])


def close_from_logret(close0: float, worlds_logret: np.ndarray) -> np.ndarray:
    """
    close[t] = close0 * exp(cumsum(logret[t]))
    worlds_logret: (N, T)
    """
    cumsum = np.cumsum(worlds_logret, axis=1)
    return close0 * np.exp(cumsum)


def make_ohlc_from_close_only(
    datetime: pd.Series,
    close: np.ndarray,
    volume_template: np.ndarray | None = None
) -> pd.DataFrame:
    """
    Reconstrucción OHLC mínima, coherente:
    - Open[t] = Close[t-1]
    - High/Low se aproximan con max/min(Open,Close) (sin wicks). (MVP)
    Esto NO pretende ser el OHLC final “realista”; lo dejamos como placeholder.
    """
    close = close.astype(float)
    open_ = np.empty_like(close)
    open_[0] = close[0]
    open_[1:] = close[:-1]

    high = np.maximum(open_, close)
    low = np.minimum(open_, close)

    if volume_template is None:
        volume = np.zeros_like(close)
    else:
        # sample simple: mismo largo; si viene de real, solo recorta/ajusta
        if len(volume_template) == len(close):
            volume = volume_template.copy()
        else:
            volume = np.resize(volume_template, len(close))

    return pd.DataFrame({
        "datetime": datetime.reset_index(drop=True),
        "Open": open_,
        "High": high,
        "Low": low,
        "Close": close,
        "Volume": volume
    })
