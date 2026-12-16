"""Eliminatorias de Worlds (8 equipos, Bo5): sorteo de cuartos, simulación y picks.

Reglas (lolesports.com, Worlds 2026 primer):
- Cuartos: los dos 3-0 se cruzan con dos de los tres 3-2; los otros cuatro
  (tres 3-1 y el 3-2 restante) se sortean entre sí.
- Sin confirmar, como parámetros: `mitades_opuestas` (los dos 3-0 en mitades
  distintas del cuadro) y `misma_region` (si se permiten cruces de la misma región).

Orden de las casillas del cuadro: cuartos Q1–Q4, semifinal 1 = Q1 vs Q2,
semifinal 2 = Q3 vs Q4, final = S1 vs S2. Un resultado es el vector de los 7
ganadores [Q1, Q2, Q3, Q4, S1, S2, campeón].

El Pick'Em rellena el cuadro entero antes de cuartos: con los cruces fijos hay
2^4 · 2^2 · 2 = 128 cuadros coherentes, y se elige por fuerza bruta el de más
puntos esperados sobre las mismas simulaciones (puntos por ronda configurables).
"""

from itertools import permutations, product

import numpy as np

from lolml.features.elo import p_serie
from lolml.sim.suizo import p_partida_neutral

RONDAS = ("cuartos", "semis", "final")
# ronda de cada una de las 7 casillas de ganador
RONDA_CASILLA = (0, 0, 0, 0, 1, 1, 2)


def _emparejamientos(eqs: list[int]) -> list[list[tuple[int, int]]]:
    """Todas las formas de partir una lista par en parejas (sin orden)."""
    if not eqs:
        return [[]]
    a, resto = eqs[0], eqs[1:]
    out = []
    for i, b in enumerate(resto):
        for sub in _emparejamientos(resto[:i] + resto[i + 1 :]):
            out.append([(a, b), *sub])
    return out


def sorteos_validos(
    tres_cero: list[int],
    tres_uno: list[int],
    tres_dos: list[int],
    region: list[str] | None = None,
    misma_region: bool = True,
) -> list[tuple[list[tuple[int, int]], list[tuple[int, int]]]]:
    """Sorteos posibles como (cruces de los 3-0, cruces del resto)."""
    if (len(tres_cero), len(tres_uno), len(tres_dos)) != (2, 3, 3):
        raise ValueError("Los cuartos necesitan dos 3-0, tres 3-1 y tres 3-2")
    out = []
    for x, y in permutations(tres_dos, 2):
        con_3_0 = [(tres_cero[0], x), (tres_cero[1], y)]
        resto = tres_uno + [t for t in tres_dos if t not in (x, y)]
        for otros in _emparejamientos(resto):
            pares = con_3_0 + otros
            if misma_region or all(region[a] != region[b] for a, b in pares):
                out.append((con_3_0, otros))
    return out


def sortear_cuartos(
    tres_cero: list[int],
    tres_uno: list[int],
    tres_dos: list[int],
    rng: np.random.Generator,
    region: list[str] | None = None,
    mitades_opuestas: bool = True,
    misma_region: bool = True,
) -> list[tuple[int, int]]:
    """Los 4 cruces de cuartos en orden de casilla (Q1, Q2, Q3, Q4).

    Uniforme entre los sorteos válidos. Con `mitades_opuestas` los cruces de los
    3-0 van a Q1 y Q3 y los otros dos a Q2 y Q4; si no, las 4 parejas se colocan
    al azar.
    """
    validos = sorteos_validos(tres_cero, tres_uno, tres_dos, region, misma_region)
    if not validos:
        raise ValueError("No hay sorteo de cuartos sin cruces de la misma región")
    con_3_0, otros = validos[rng.integers(len(validos))]
    if mitades_opuestas:
        a = [con_3_0[i] for i in rng.permutation(2)]
        b = [otros[i] for i in rng.permutation(2)]
        return [a[0], b[0], a[1], b[1]]
    pares = con_3_0 + otros
    return [pares[i] for i in rng.permutation(4)]


def matriz_bo(f: np.ndarray, beta: float, bo: int = 5) -> np.ndarray:
    """P[i, j] = P(i gana la serie a j) al mejor de `bo`, con lado neutro."""
    return p_serie(p_partida_neutral(f, beta), bo)


def jugar_cuadro(
    P: np.ndarray, cuartos: list[tuple[int, int]], rng, registro: list | None = None
) -> np.ndarray:
    """Un cuadro completo: los 7 ganadores [Q1, Q2, Q3, Q4, S1, S2, campeón].

    Si se pasa `registro`, se añade (fase, a, b, ganador) por serie.
    """

    def serie(fase, i, j):
        g = i if rng.random() < P[i, j] else j
        if registro is not None:
            registro.append((fase, i, j, g))
        return g

    q = [serie("cuartos", a, b) for a, b in cuartos]
    s1, s2 = serie("semis", q[0], q[1]), serie("semis", q[2], q[3])
    return np.array([*q, s1, s2, serie("final", s1, s2)])


def simular_cuadro(
    fuerzas: np.ndarray,
    beta: float,
    rng: np.random.Generator,
    cuartos: list[tuple[int, int]] | None = None,
    resultados: np.ndarray | None = None,
    region: list[str] | None = None,
    mitades_opuestas: bool = True,
    misma_region: bool = True,
    bo: int = 5,
    series: list | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simula n cuadros, uno por fila de `fuerzas` (n, T).

    - `cuartos`: los 4 cruces oficiales (índices, en orden de casilla). Si es None,
      se sortean en cada iteración a partir de `resultados` (n, T), la salida de
      `suizo.simular_suizo` con la misma fila de fuerzas (0 = 3-0, 1 = 3-1, 2 = 3-2).

    - `series`: si se pasa, cada iteración añade sus series como (fase, a, b, bo,
      ganador): a la lista `series[it]` si ya existe (la de la fase suiza) o en una
      lista nueva. No consume números aleatorios.

    Devuelve (cruces (n, 4, 2), ganadores (n, 7)).
    """
    n = len(fuerzas)
    cruces = np.empty((n, 4, 2), dtype=np.int16)
    ganadores = np.empty((n, 7), dtype=np.int16)
    for it in range(n):
        if cuartos is not None:
            q = cuartos
        else:
            r = resultados[it]
            q = sortear_cuartos(
                np.flatnonzero(r == 0).tolist(),
                np.flatnonzero(r == 1).tolist(),
                np.flatnonzero(r == 2).tolist(),
                rng,
                region,
                mitades_opuestas,
                misma_region,
            )
        cruces[it] = q
        reg: list | None = [] if series is not None else None
        ganadores[it] = jugar_cuadro(matriz_bo(fuerzas[it], beta, bo), q, rng, reg)
        if series is not None:
            jugadas = [(fase, a, b, bo, g) for fase, a, b, g in reg]
            if it < len(series):
                series[it].extend(jugadas)
            else:
                series.append(jugadas)
    return cruces, ganadores


def prob_rondas(cruces: np.ndarray, ganadores: np.ndarray, T: int) -> np.ndarray:
    """(T, 4): P(cuartos), P(semis), P(final), P(campeón) de cada equipo."""
    n = len(ganadores)

    def frec(x):
        return np.bincount(x.ravel(), minlength=T)[:T] / n

    return np.stack(
        [frec(cruces), frec(ganadores[:, :4]), frec(ganadores[:, 4:6]), frec(ganadores[:, 6])],
        axis=1,
    )


# ----------------------------------------------------------------------------- Pick'Em


def cuadros_coherentes(cuartos: list[tuple[int, int]]) -> np.ndarray:
    """(128, 7): todos los cuadros rellenables con los cruces de cuartos fijos."""
    out = []
    for q in product(*cuartos):
        for s1, s2 in product(q[:2], q[2:]):
            for c in (s1, s2):
                out.append([*q, s1, s2, c])
    return np.array(out, dtype=np.int16)


def pesos_casillas(puntos: dict[str, float]) -> np.ndarray:
    """Puntos de cada casilla a partir de los puntos por ronda {'cuartos', 'semis', 'final'}."""
    faltan = set(RONDAS) - set(puntos)
    if faltan:
        raise ValueError(f"Faltan puntos para las rondas: {sorted(faltan)}")
    return np.array([float(puntos[RONDAS[r]]) for r in RONDA_CASILLA])


def puntos_por_simulacion(ganadores: np.ndarray, picks: np.ndarray, peso: np.ndarray) -> np.ndarray:
    """(n, k): puntos de cada uno de los k cuadros `picks` (k, 7) en cada simulación."""
    aciertos = ganadores[:, None, :] == picks[None, :, :]
    return aciertos @ peso


def optimizar_cuadro(
    ganadores: np.ndarray, cuartos: list[tuple[int, int]], puntos: dict[str, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuerza bruta sobre los 128 cuadros coherentes con las mismas simulaciones.

    Devuelve (cuadros (128, 7) ordenados de más a menos puntos esperados,
    puntos esperados (128,), puntos del mejor en cada simulación (n,)).
    Empates (p. ej. casillas que no puntúan): gana el de más aciertos esperados.
    """
    todos = cuadros_coherentes(cuartos)
    pts = puntos_por_simulacion(ganadores, todos, pesos_casillas(puntos))
    media = pts.mean(axis=0)
    aciertos = puntos_por_simulacion(ganadores, todos, np.ones(7)).mean(axis=0)
    orden = np.lexsort((-aciertos, -np.round(media, 12)))
    return todos[orden], media[orden], pts[:, orden[0]]
