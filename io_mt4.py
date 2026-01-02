import pandas as pd
from pathlib import Path

def read_mt4_bar_csv(path: Path, datetime_format: str) -> pd.DataFrame:
    """
    Lee CSV sin header:
    Date,Time,Open,High,Low,Close,Volume
    Date: yyyy.MM.dd
    Time: HH:mm
    Devuelve DF con columnas: datetime, Open, High, Low, Close, Volume
    """
    df = pd.read_csv(
        path,
        header=None,
        names=["Date", "Time", "Open", "High", "Low", "Close", "Volume"],
        dtype={"Date": str, "Time": str},
    )
    df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], format=datetime_format)
    df = df.drop(columns=["Date", "Time"]).sort_values("datetime").reset_index(drop=True)

    # numeric
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["datetime", "Open", "High", "Low", "Close"]).reset_index(drop=True)
    return df


def export_mt4_bar_csv(df, out_path: Path, include_header: bool = False) -> None:
    """
    Exporta en formato MT4 bar:
    Date,Time,Open,High,Low,Close,Volume
    """
    dfx = df.copy()
    dfx["Date"] = dfx["datetime"].dt.strftime("%Y.%m.%d")
    dfx["Time"] = dfx["datetime"].dt.strftime("%H:%M")
    dfx = dfx[["Date", "Time", "Open", "High", "Low", "Close", "Volume"]]

    dfx.to_csv(out_path, index=False, header=include_header, float_format="%.6f")
