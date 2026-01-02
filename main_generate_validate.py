import numpy as np
import pandas as pd

from config import Config, ensure_dirs
from io_mt4 import read_mt4_bar_csv, export_mt4_bar_csv
from reconstruct import logret_from_close, close_from_logret, make_ohlc_from_close_only
from bootstrap_mbb import generate_worlds_mbb
from quality import quality_report
from plots import plot_close_real_vs_worlds, plot_metric_hist

def main():
    cfg = Config()
    ensure_dirs(cfg)

    # 1) Load real data
    df_real = read_mt4_bar_csv(cfg.input_file, cfg.date_format)
    dt = df_real["datetime"]
    close_real = df_real["Close"].to_numpy(dtype=float)

    # 2) Compute log-returns (base)
    r_real = logret_from_close(close_real)

    # 3) Generate worlds (MBB)
    worlds_logret = generate_worlds_mbb(
        logret_real=r_real,
        n_scenarios=cfg.n_scenarios,
        block_len=cfg.block_len,
        seed=cfg.seed
    )

    # 4) Quality report (before using worlds)
    q = quality_report(r_real, worlds_logret, cfg)
    q_path = cfg.out_dir / "quality_report.csv"
    q.to_csv(q_path)

    pass_rate = float(q["pass"].mean())
    print("\n=== CALIDAD: Mundos Sintéticos (MBB) ===")
    print(q[["pass", "std_ratio", "ks", "acf_rmse", "acf2_rmse", "tail_ratio_3sigma"]].head(10))
    print(f"\nPASS rate calidad: {pass_rate*100:.1f}%  (N={cfg.n_scenarios})")
    print(f"Reporte guardado en: {q_path}")

    # 5) Reconstruct Close paths (para visualizar y para futuros backtests)
    close0 = float(close_real[0])
    close_worlds = close_from_logret(close0, worlds_logret)

    # 6) Save artifacts (para reusar sin recalcular)
    if cfg.save_npz:
        npz_path = cfg.out_dir / "worlds_mbb.npz"
        np.savez_compressed(
            npz_path,
            datetime=dt.astype("datetime64[ns]").to_numpy(),
            close_real=close_real,
            logret_real=r_real,
            worlds_logret=worlds_logret,
            close_worlds=close_worlds,
            quality_pass=q["pass"].to_numpy()
        )
        print(f"\nMundos guardados en: {npz_path}")

    # 7) Plots (real vs mundos + histogramas de métricas)
    plot_close_real_vs_worlds(dt, close_real, close_worlds, n_plot=cfg.plot_n_worlds)
    plot_metric_hist(q["ks"].values, "Distribución KS (real vs sintético)", "KS")
    plot_metric_hist(q["std_ratio"].values, "Distribución ratio de volatilidad (std_syn/std_real)", "std ratio")

    # 8) (Opcional) exportar CSV por mundo en formato MT4 (solo si te sirve)
    if cfg.save_csv_per_world:
        passing = q[q["pass"]].index.to_list()
        to_export = passing[:cfg.max_worlds_to_export_csv]
        print(f"\nExportando {len(to_export)} mundos PASS a CSV (MT4 bar) ...")

        for idx in to_export:
            i = idx - 1
            # Reconstruimos OHLC mínimo (placeholder)
            df_ohlc = make_ohlc_from_close_only(
                datetime=dt,
                close=close_worlds[i],
                volume_template=df_real["Volume"].to_numpy(dtype=float)
            )
            out_csv = cfg.out_dir / f"XAUUSD_H1_synth_{idx:03d}.csv"
            export_mt4_bar_csv(df_ohlc, out_csv, include_header=False)

        print(f"CSVs exportados en: {cfg.out_dir}")

if __name__ == "__main__":
    main()