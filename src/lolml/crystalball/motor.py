"""De series simuladas a partidas: marcador condicionado al ganador y orden de partidas.

El ganador de cada serie ya lo decidió el simulador (Play-In, suiza, cuadro) con
su generador. Aquí, con un generador aparte, se sortea el marcador condicionado
a ese ganador: si gana el que necesita k victorias y la prob. de ganar una
partida es p, el perdedor se lleva j ∈ {0, …, k−1} partidas con
P(j | gana) ∝ C(k−1+j, j)·(1−p)^j. La última partida la gana el ganador; las
anteriores se ordenan al azar. Así `swiss` y `bracket` no cambian y la Crystal
Ball se juega sobre los mismos torneos simulados.
"""

from dataclasses import dataclass
from math import comb

import numpy as np

FASES = ("playin", "suizo", "cuartos", "semis", "final")


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class Series:
    sim: np.ndarray  # (S,) simulación a la que pertenece
    fase: np.ndarray  # (S,) índice en FASES
    a: np.ndarray
    b: np.ndarray
    bo: np.ndarray
    ganador: np.ndarray
    perdedor: np.ndarray
    p: np.ndarray  # P(ganador gana una partida), lado neutro
    victorias_perdedor: np.ndarray  # marcador: ganador k, perdedor j


@dataclass
class Partidas:
    serie: np.ndarray  # (G,) índice en Series
    sim: np.ndarray
    fase: np.ndarray
    n_en_serie: np.ndarray  # 0, 1, …
    ganador: np.ndarray
    perdedor: np.ndarray

    def __len__(self) -> int:
        return len(self.serie)


def aplanar(series_por_sim: list[list[tuple]], fuerzas: np.ndarray, beta: float) -> Series:
    """Lista de series por simulación (fase, a, b, bo, ganador) → arrays planos."""
    filas = [(it, *s) for it, jugadas in enumerate(series_por_sim) for s in jugadas]
    sim = np.array([f[0] for f in filas], dtype=np.int32)
    fase = np.array([FASES.index(f[1]) for f in filas], dtype=np.int8)
    a = np.array([f[2] for f in filas], dtype=np.int32)
    b = np.array([f[3] for f in filas], dtype=np.int32)
    bo = np.array([f[4] for f in filas], dtype=np.int8)
    g = np.array([f[5] for f in filas], dtype=np.int32)
    perd = np.where(g == a, b, a)
    d = fuerzas[sim, g] - fuerzas[sim, perd]
    p = 0.5 * (_sig(d + beta) + _sig(d - beta))  # igual que suizo.p_partida_neutral
    return Series(sim, fase, a, b, bo, g, perd, p, np.zeros(len(filas), dtype=np.int8))


def sortear_marcadores(s: Series, rng: np.random.Generator) -> None:
    """Rellena `victorias_perdedor` condicionado al ganador ya decidido."""
    j = np.zeros(len(s.bo), dtype=np.int8)
    for bo in np.unique(s.bo):
        k = (int(bo) + 1) // 2
        m = s.bo == bo
        if k == 1:
            continue
        q = 1.0 - s.p[m]
        pesos = np.stack([comb(k - 1 + i, i) * q**i for i in range(k)], axis=1)
        acum = np.cumsum(pesos / pesos.sum(axis=1, keepdims=True), axis=1)
        u = rng.random(m.sum())[:, None]
        j[m] = (u > acum[:, :-1]).sum(axis=1)
    s.victorias_perdedor = j


def expandir(s: Series, rng: np.random.Generator) -> Partidas:
    """Una fila por partida, en orden dentro de cada serie."""
    k = (s.bo.astype(int) + 1) // 2
    j = s.victorias_perdedor.astype(int)
    m = k + j  # partidas jugadas
    ancho = int(m.max()) - 1 if len(m) else 0
    # posiciones de las victorias del perdedor entre las m−1 primeras partidas
    u = rng.random((len(m), max(ancho, 1)))
    u[np.arange(max(ancho, 1))[None, :] >= (m - 1)[:, None]] = np.inf
    rango = np.argsort(np.argsort(u, axis=1), axis=1)
    gana_perdedor = rango < j[:, None]

    serie = np.repeat(np.arange(len(m)), m)
    n_en = np.arange(len(serie)) - np.repeat(np.cumsum(m) - m, m)
    ultima = n_en == np.repeat(m - 1, m)
    pos = np.minimum(n_en, max(ancho, 1) - 1)
    perd_gana = np.where(ultima, False, gana_perdedor[serie, pos])
    ganador = np.where(perd_gana, s.perdedor[serie], s.ganador[serie])
    perdedor = np.where(perd_gana, s.ganador[serie], s.perdedor[serie])
    return Partidas(
        serie=serie.astype(np.int32),
        sim=s.sim[serie],
        fase=s.fase[serie],
        n_en_serie=n_en.astype(np.int8),
        ganador=ganador.astype(np.int32),
        perdedor=perdedor.astype(np.int32),
    )
