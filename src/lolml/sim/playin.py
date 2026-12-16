"""Play-In de 4 equipos en doble eliminación (Bo5): cálculo exacto por enumeración.

Con 4 equipos hay como mucho 5 series y 2^5 caminos, así que no hace falta
simular: para una matriz de probabilidades de serie se recorre cada camino. La
incertidumbre del modelo se integra promediando ese cálculo exacto sobre
muestras de las fuerzas (Laplace conjunto).

Formatos:
- "A": R1 (a-b, c-d) → final superior (ganadores) y ronda inferior (perdedores)
        → final inferior (perdedor sup. vs ganador inf.) → gran final.
- "B": el ganador de la final superior se clasifica directamente.
"""

from collections import defaultdict
from itertools import product

import numpy as np

from lolml.features.elo import p_serie


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def matriz_series(fuerzas: np.ndarray, beta: float, bo: int) -> np.ndarray:
    """P[i, j] = P(i gana la serie a j), con lado neutro en cada partida."""
    d = fuerzas[:, None] - fuerzas[None, :]
    p = 0.5 * (_sig(d + beta) + _sig(d - beta))
    return np.vectorize(lambda x: p_serie(float(x), bo))(p)


def _caminos(P: np.ndarray, ronda1):
    """Itera (prob, nodos) sobre los resultados de R1, final superior y ronda inferior."""
    (a, b), (c, d) = ronda1
    for r1a, r1b, uf, lr in product([0, 1], repeat=4):
        w1, l1 = (a, b) if r1a == 0 else (b, a)
        w2, l2 = (c, d) if r1b == 0 else (d, c)
        wu, lu = (w1, w2) if uf == 0 else (w2, w1)
        wl, ll = (l1, l2) if lr == 0 else (l2, l1)
        q = P[w1, l1] * P[w2, l2] * P[wu, lu] * P[wl, ll]
        yield q, {"w1": w1, "w2": w2, "l1": l1, "l2": l2, "wu": wu, "lu": lu, "wl": wl}


def doble_eliminacion(P: np.ndarray, ronda1, formato: str = "A"):
    """(p_clasifica[i], series) con series = {(ronda, i, j): P(se juega)}, i < j."""
    clasifica = np.zeros(len(P))
    series: dict[tuple[str, int, int], float] = defaultdict(float)
    for x, y in ronda1:
        series[("R1", *sorted((x, y)))] = 1.0
    for q, n in _caminos(P, ronda1):
        q_r1 = P[n["w1"], n["l1"]] * P[n["w2"], n["l2"]]
        # cada combinación de R1 aparece 4 veces (uf, lr): repartir su peso
        series[("Final superior", *sorted((n["w1"], n["w2"])))] += q_r1 / 4
        if formato == "B":
            clasifica[n["wu"]] += q
            continue
        series[("Ronda inferior", *sorted((n["l1"], n["l2"])))] += q_r1 / 4
        lu, wl, wu = n["lu"], n["wl"], n["wu"]
        series[("Final inferior", *sorted((lu, wl)))] += q
        for wlf, p_lf in ((lu, P[lu, wl]), (wl, P[wl, lu])):
            series[("Gran final", *sorted((wu, wlf)))] += q * p_lf
            clasifica[wu] += q * p_lf * P[wu, wlf]
            clasifica[wlf] += q * p_lf * P[wlf, wu]
    return clasifica, dict(series)


def ganador_aleatorio(
    P: np.ndarray, ronda1, rng: np.random.Generator, formato: str = "A", registro=None
):
    """Un camino aleatorio del cuadro; devuelve el índice del clasificado.

    Con una sola pareja en `ronda1` el Play-In es una serie única (Worlds 2025).
    Si se pasa `registro`, se añade (i, j, ganador) por cada serie jugada.
    """

    def serie(i, j):
        g, p = (i, j) if rng.random() < P[i, j] else (j, i)
        if registro is not None:
            registro.append((i, j, g))
        return g, p

    if len(ronda1) == 1:
        return serie(*ronda1[0])[0]
    (a, b), (c, d) = ronda1
    w1, l1 = serie(a, b)
    w2, l2 = serie(c, d)
    wu, lu = serie(w1, w2)
    if formato == "B":
        return wu
    wl, _ = serie(l1, l2)
    wlf, _ = serie(lu, wl)
    return serie(wu, wlf)[0]


def simular_playin(
    muestras_fuerza: np.ndarray, beta: float, ronda1, bo: int = 5, formato: str = "A"
):
    """Promedia el cálculo exacto sobre muestras (n, 4) de fuerzas.

    Devuelve (p_clasifica, series) donde series[(ronda, i, j)] = (P(se juega),
    P(i gana | se juega)) promediadas sobre la incertidumbre.
    """
    acc_c = np.zeros(muestras_fuerza.shape[1])
    jugar: dict = defaultdict(float)
    gana: dict = defaultdict(float)
    for f in muestras_fuerza:
        P = matriz_series(f, beta, bo)
        c, s = doble_eliminacion(P, ronda1, formato)
        acc_c += c
        for k, v in s.items():
            jugar[k] += v
            gana[k] += v * P[k[1], k[2]]
    n = len(muestras_fuerza)
    series = {k: (jugar[k] / n, gana[k] / jugar[k] if jugar[k] else float("nan")) for k in jugar}
    return acc_c / n, series
