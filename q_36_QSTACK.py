"""
QSTACK - Quantum Stacking Regression
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import random
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.utils import algorithm_globals

SEED = 39
np.random.seed(SEED)
random.seed(SEED)
algorithm_globals.random_seed = SEED

CSV_DRAWN = "/Users/4c/Desktop/GHQ/data/loto7hh_4582_k22.csv"
CSV_ALL   = "/Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv"

MIN_VAL = [1, 2, 3, 4, 5, 6, 7]
MAX_VAL = [33, 34, 35, 36, 37, 38, 39]
NUM_QUBITS = 5
LAMBDA_REG = 0.01


def load_draws():
    df = pd.read_csv(CSV_DRAWN)
    return df.values


def build_empirical(draws, pos):
    n_states = 1 << NUM_QUBITS
    freq = np.zeros(n_states)
    for row in draws:
        v = int(row[pos]) - MIN_VAL[pos]
        if v >= n_states:
            v = v % n_states
        freq[v] += 1
    return freq / freq.sum()


def value_to_features(v):
    theta = v * np.pi / 31.0
    return np.array([theta * (k + 1) for k in range(NUM_QUBITS)])


def compute_quantum_kernel():
    n_states = 1 << NUM_QUBITS
    fmap = ZZFeatureMap(feature_dimension=NUM_QUBITS, reps=1)

    statevectors = []
    for v in range(n_states):
        feat = value_to_features(v)
        circ = fmap.assign_parameters(feat)
        sv = Statevector.from_instruction(circ)
        statevectors.append(sv)

    K = np.zeros((n_states, n_states))
    for i in range(n_states):
        for j in range(i, n_states):
            fid = abs(statevectors[i].inner(statevectors[j])) ** 2
            K[i, j] = fid
            K[j, i] = fid

    return K


def ridge_predict(K, y, lam):
    n = K.shape[0]
    alpha = np.linalg.solve(K + lam * np.eye(n), y)
    return K @ alpha


def svr_predict(K, y, C=1.0, eps=0.01, max_iter=300):
    n = len(y)
    a = np.zeros(n)
    a_star = np.zeros(n)
    for _ in range(max_iter):
        for i in range(n):
            f_i = float(K[i] @ (a - a_star))
            a[i] = np.clip(a[i] + 0.01 * (y[i] - f_i - eps), 0, C)
            a_star[i] = np.clip(a_star[i] + 0.01 * (f_i - y[i] - eps), 0, C)
    return K @ (a - a_star)


def gpr_predict(K, y, noise=0.01):
    n = K.shape[0]
    L = np.linalg.cholesky(K + noise * np.eye(n))
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    return K @ alpha


def knn_predict(K, y, k=5):
    n = K.shape[0]
    pred = np.zeros(n)
    for i in range(n):
        sims = K[i].copy()
        sims[i] = -1.0
        top_k = np.argsort(sims)[::-1][:k]
        w = sims[top_k]
        w_sum = w.sum()
        if w_sum > 0:
            pred[i] = np.dot(w, y[top_k]) / w_sum
        else:
            pred[i] = y[top_k].mean()
    return pred


def huber_predict(K, y, lam=0.01, delta=0.02, max_iter=100):
    n = K.shape[0]
    alpha = np.linalg.solve(K + lam * np.eye(n), y)
    for _ in range(max_iter):
        pred = K @ alpha
        r = y - pred
        w = np.where(np.abs(r) > delta, delta / (np.abs(r) + 1e-10), 1.0)
        W = np.diag(w)
        alpha_new = np.linalg.solve(K.T @ W @ K + lam * np.eye(n),
                                     K.T @ W @ y)
        if np.max(np.abs(alpha_new - alpha)) < 1e-8:
            break
        alpha = alpha_new
    return K @ alpha


def stacking_meta(base_preds, y, lam=LAMBDA_REG):
    S = np.column_stack(base_preds)
    w = np.linalg.solve(S.T @ S + lam * np.eye(S.shape[1]), S.T @ y)
    w = np.maximum(w, 0)
    if w.sum() > 0:
        w /= w.sum()
    return S @ w, w


def greedy_combo(dists):
    combo = []
    used = set()
    for pos in range(7):
        ranked = sorted(enumerate(dists[pos]),
                        key=lambda x: x[1], reverse=True)
        for mv, score in ranked:
            actual = int(mv) + MIN_VAL[pos]
            if actual > MAX_VAL[pos]:
                continue
            if actual in used:
                continue
            if combo and actual <= combo[-1]:
                continue
            combo.append(actual)
            used.add(actual)
            break
    return combo


def main():
    draws = load_draws()
    print(f"Ucitano izvucenih kombinacija: {len(draws)}")

    df_all_head = pd.read_csv(CSV_ALL, nrows=3)
    print(f"Graf svih kombinacija: {CSV_ALL}")
    print(f"  Primer: {df_all_head.values[0].tolist()} ... "
          f"{df_all_head.values[-1].tolist()}")

    print(f"\n--- Kvantni kernel (ZZFeatureMap, {NUM_QUBITS}q, reps=1) ---")
    K = compute_quantum_kernel()
    print(f"  Kernel matrica: {K.shape}, rang: {np.linalg.matrix_rank(K)}")

    model_names = ["QKR", "QSVR", "QGPR", "QKNN", "QHR"]

    print(f"\n--- QSTACK po pozicijama (5 baza + meta) ---")
    dists = []
    for pos in range(7):
        y = build_empirical(draws, pos)

        p1 = ridge_predict(K, y, lam=0.01)
        p2 = svr_predict(K, y)
        p3 = gpr_predict(K, y)
        p4 = knn_predict(K, y)
        p5 = huber_predict(K, y)

        base = [p1, p2, p3, p4, p5]
        meta_pred, weights = stacking_meta(base, y)

        meta_pred = meta_pred - meta_pred.min()
        if meta_pred.sum() > 0:
            meta_pred /= meta_pred.sum()
        dists.append(meta_pred)

        w_str = ", ".join(f"{n}:{w:.2f}"
                          for n, w in zip(model_names, weights))
        top_idx = np.argsort(meta_pred)[::-1][:3]
        info = " | ".join(
            f"{i + MIN_VAL[pos]}:{meta_pred[i]:.3f}" for i in top_idx)
        print(f"  Poz {pos+1}: w=[{w_str}]  {info}")

    combo = greedy_combo(dists)

    print(f"\n{'='*50}")
    print(f"Predikcija (QSTACK, deterministicki, seed={SEED}):")
    print(combo)
    print(f"{'='*50}")


if __name__ == "__main__":
    main()


"""
Ucitano izvucenih kombinacija: 4582
Graf svih kombinacija: /Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv
  Primer: [1, 2, 3, 4, 5, 6, 7] ... [1, 2, 3, 4, 5, 6, 9]

--- Kvantni kernel (ZZFeatureMap, 5q, reps=1) ---
  Kernel matrica: (32, 32), rang: 32

--- QSTACK po pozicijama (5 baza + meta) ---
  Poz 1: w=[QKR:0.27, QSVR:0.19, QGPR:0.27, QKNN:0.01, QHR:0.27]  1:0.161 | 2:0.141 | 3:0.125
  Poz 2: w=[QKR:0.26, QSVR:0.18, QGPR:0.26, QKNN:0.04, QHR:0.26]  8:0.085 | 5:0.076 | 7:0.074
  Poz 3: w=[QKR:0.26, QSVR:0.17, QGPR:0.26, QKNN:0.06, QHR:0.26]  13:0.065 | 12:0.064 | 14:0.063
  Poz 4: w=[QKR:0.25, QSVR:0.17, QGPR:0.25, QKNN:0.09, QHR:0.25]  23:0.066 | 21:0.065 | 18:0.064
  Poz 5: w=[QKR:0.25, QSVR:0.17, QGPR:0.25, QKNN:0.07, QHR:0.25]  29:0.064 | 26:0.063 | 27:0.063
  Poz 6: w=[QKR:0.26, QSVR:0.18, QGPR:0.26, QKNN:0.03, QHR:0.26]  33:0.084 | 32:0.083 | 35:0.081
  Poz 7: w=[QKR:0.27, QSVR:0.20, QGPR:0.27, QKNN:0.00, QHR:0.27]  7:0.183 | 38:0.153 | 37:0.132

==================================================
Predikcija (QSTACK, deterministicki, seed=39):
[1, 8, 13, 23, 29, 33, 38]
==================================================
"""


"""
QSTACK - Quantum Stacking Regression:

5 baznih kvantnih regresora nad istim kernelom:

1.QKR (Ridge)
2.QSVR (Support Vector)
3.QGPR (Gaussian Process)
4.QKNN (K-Nearest Neighbors)
5.QHR (Huber Robust)

Meta-regresor: uci optimalne tezine za svaki bazni model po poziciji (nenegativni, normalizovani)
Pokazuje koliko svaki model doprinosi za svaku poziciju - razlicite pozicije mogu preferirati razlicite modele
Za razliku od QBAG (q_19) koji koristi prosti prosek, QSTACK uci optimalne tezine
Deterministicki, brz (jedan kernel, 5 brzih regresora + meta)
"""