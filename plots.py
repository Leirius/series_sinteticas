import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def plot_close_real_vs_worlds(dt: pd.Series, close_real: np.ndarray, close_worlds: np.ndarray, n_plot: int = 20):
    plt.figure(figsize=(14, 6))
    plt.plot(dt, close_real, linewidth=2.5, label="REAL")
    n_plot = min(n_plot, close_worlds.shape[0])
    for i in range(n_plot):
        plt.plot(dt, close_worlds[i], linewidth=1.0, alpha=0.7, label=f"Synth {i+1}")
    plt.title("Close: Real vs Mundos Sintéticos")
    plt.xlabel("Fecha")
    plt.ylabel("Close")
    plt.grid(True, alpha=0.3)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.show()

def plot_metric_hist(values: np.ndarray, title: str, xlabel: str):
    plt.figure(figsize=(10, 4))
    plt.hist(values, bins=30)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Frecuencia")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
