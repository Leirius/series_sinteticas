import numpy as np
import pandas as pd
from pathlib import Path

NPZ_PATH = Path("outputs/worlds_mbb.npz")
BLOCK_LEN = 48  # usa el mismo block_len que en bootstrap

def hash_row(a: np.ndarray) -> int:
    # hash rápido para detectar duplicados exactos
    return hash(a.tobytes())

def main():
    data = np.load(NPZ_PATH, allow_pickle=True)
    r_real = data["logret_real"]            # (T,)
    worlds = data["worlds_logret"]          # (N,T)
    N, T = worlds.shape

    print(f"N worlds: {N}, T: {T}")

    # 1) Duplicados exactos (debería ser 0)
    hashes = [hash_row(worlds[i]) for i in range(N)]
    dup_count = N - len(set(hashes))
    print(f"Exact duplicate worlds: {dup_count} (esperado: 0)")

    # 2) Similaridad con el real (correlación de retornos)
    corr_real = np.array([np.corrcoef(worlds[i], r_real)[0,1] for i in range(N)])
    print("\nCorr(world, real) summary:")
    print(pd.Series(corr_real).describe(percentiles=[0.05, 0.5, 0.95]))

    # 3) Similaridad entre mundos (correlación promedio por mundo vs resto)
    # Ojo: O(N^2). Para N=100 está ok.
    corr_mat = np.corrcoef(worlds)  # NxN
    # quitamos diagonal
    upper = corr_mat[np.triu_indices(N, k=1)]
    print("\nPairwise Corr(world_i, world_j) summary:")
    print(pd.Series(upper).describe(percentiles=[0.05, 0.5, 0.95]))

    # 4) “Repetición interna” (cuántos bloques distintos usa cada mundo)
    # cuenta bloques únicos dentro del mundo (hash por ventana BLOCK_LEN)
    unique_blocks_ratio = []
    for i in range(N):
        w = worlds[i]
        block_hashes = []
        for s in range(0, T - BLOCK_LEN + 1, BLOCK_LEN):
            block_hashes.append(hash(w[s:s+BLOCK_LEN].tobytes()))
        unique_blocks_ratio.append(len(set(block_hashes)) / max(1, len(block_hashes)))

    print("\nUnique blocks ratio (por mundo) summary:")
    print(pd.Series(unique_blocks_ratio).describe(percentiles=[0.05, 0.5, 0.95]))

    # Heurísticas sugeridas (ajustables):
    # - Exact duplicates: 0
    # - Pairwise corr median cerca de 0 (ideal), o al menos no muy alta.
    # - Unique blocks ratio alto (cerca de 1) => evita repetición excesiva de los mismos bloques.

if __name__ == "__main__":
    main()
