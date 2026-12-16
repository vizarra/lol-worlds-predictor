"""Fase suiza de Worlds (16 equipos, 5 rondas, 3 victorias clasifican) y optimizador.

Reglas (lolesports.com, Worlds 2026 primer):
- Ronda 1: sorteo bombo 1 vs 4 y 2 vs 3, sin cruces de la misma región.
- Rondas 2–5: rival al azar con el mismo récord, sin revanchas (misma región permitida).
- Bo1 o Bo3 según `regla_bo` (configurable hasta confirmarlo en el reglamento).

Cada iteración usa una muestra conjunta de las fuerzas (incertidumbre del modelo),
así que equipos de la misma liga suben o bajan juntos.
"""

from collections.abc import Callable
from itertools import permutations

import numpy as np
from scipy.optimize import linear_sum_assignment

from lolml.features.elo import p_serie

RECORDS = ["3-0", "3-1", "3-2", "2-3", "1-3", "0-3"]


def regla_bo(nombre: str) -> Callable[[int, int], int]:
    """Formato de cada cruce según el récord (w, l) con el que llegan ambos equipos."""
    if nombre == "plan":  # Bo3 si el cruce decide clasificación o eliminación
        return lambda v, d: 3 if (v == 2 or d == 2) else 1
    if nombre == "bo3":
        return lambda v, d: 3
    if nombre == "bo1":
        return lambda v, d: 1
    raise ValueError(f"regla_bo desconocida: {nombre}")


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def p_partida_neutral(f: np.ndarray, beta: float) -> np.ndarray:
    d = f[:, None] - f[None, :]
    return 0.5 * (_sig(d + beta) + _sig(d - beta))


def emparejar(grupo: list[int], jugados: set, rng: np.random.Generator) -> list[tuple[int, int]]:
    """Empareja al azar sin revanchas (backtracking). Si es imposible, permite revanchas."""
    orden = list(grupo)
    rng.shuffle(orden)

    def bt(resto):
        if not resto:
            return []
        a = resto[0]
        for i in range(1, len(resto)):
            b = resto[i]
            if frozenset((a, b)) in jugados:
                continue
            sub = bt(resto[1:i] + resto[i + 1 :])
            if sub is not None:
                return [(a, b), *sub]
        return None

    pares = bt(orden)
    if pares is None:  # no debería ocurrir con 16 equipos; se acepta una revancha
        pares = list(zip(orden[::2], orden[1::2], strict=True))
    return pares


def sortear_ronda1(
    bombos: list[list[int]], region: list[str], rng: np.random.Generator
) -> list[tuple[int, int]]:
    """Sorteo 1v4 y 2v3 sin cruces de la misma región (uniforme entre sorteos válidos)."""
    pares = []
    for alto, bajo in ((bombos[0], bombos[3]), (bombos[1], bombos[2])):
        validas = [
            perm
            for perm in permutations(bajo)
            if all(region[a] != region[b] for a, b in zip(alto, perm, strict=True))
        ]
        if not validas:
            raise ValueError("No hay sorteo de ronda 1 sin cruces de la misma región")
        perm = validas[rng.integers(len(validas))]
        pares += list(zip(alto, perm, strict=True))
    return pares


def simular_una(
    P1: np.ndarray,
    P3: np.ndarray,
    ronda1: list[tuple[int, int]],
    regla,
    rng,
    registro: list | None = None,
) -> dict[int, tuple[int, int]]:
    """Una fase suiza completa. P1/P3: P(i gana la serie a j) en Bo1/Bo3.

    Si se pasa `registro`, se añade una lista de (a, b, bo, ganador) por ronda.
    """
    equipos = [t for par in ronda1 for t in par]
    rec = {t: [0, 0] for t in equipos}
    jugados: set = set()
    pares = list(ronda1)
    while pares:
        ronda = []
        for a, b in pares:
            jugados.add(frozenset((a, b)))
            v, d = rec[a]
            P = P3 if regla(v, d) == 3 else P1
            gana_a = rng.random() < P[a, b]
            g, p = (a, b) if gana_a else (b, a)
            rec[g][0] += 1
            rec[p][1] += 1
            ronda.append((a, b, regla(v, d), g))
        if registro is not None:
            registro.append(ronda)
        grupos: dict[tuple[int, int], list[int]] = {}
        for t, (v, d) in rec.items():
            if v < 3 and d < 3:
                grupos.setdefault((v, d), []).append(t)
        pares = [par for k in sorted(grupos) for par in emparejar(grupos[k], jugados, rng)]
    return {t: (v, d) for t, (v, d) in rec.items()}


def simular_suizo(
    fuerzas: np.ndarray,
    beta: float,
    regla,
    rng: np.random.Generator,
    ronda1: list[tuple[int, int]] | None = None,
    bombos: list[list[int]] | None = None,
    region: list[str] | None = None,
    resolver_hueco: Callable[..., int] | None = None,
    hueco: int | None = None,
    series: list | None = None,
    bo_playin: int = 5,
) -> np.ndarray:
    """Simula n fases suizas, una por fila de `fuerzas` (n, T).

    - `ronda1`: los 8 cruces del sorteo oficial (índices). Si es None se sortea
      en cada iteración con `bombos` y `region`.
    - `hueco`/`resolver_hueco`: plaza aún sin equipo (ganador del Play-In); en cada
      iteración `resolver_hueco(fila, rng)` devuelve el índice del equipo que la ocupa.
    - `series`: si se pasa, se añade por iteración la lista de series jugadas como
      (fase, a, b, bo, ganador), con fase 'playin' o 'suizo'. Para el Play-In se llama
      `resolver_hueco(fila, rng, registro=lista)` y debe añadir (a, b, ganador).
      Registrar no consume números aleatorios: los resultados no cambian.

    Devuelve un array (n, T) con el índice de RECORDS de cada equipo (−1 si no jugó).
    """
    n, T = fuerzas.shape
    out = np.full((n, T), -1, dtype=np.int8)
    codigo = {(int(r[0]), int(r[2])): i for i, r in enumerate(RECORDS)}
    for it in range(n):
        f = fuerzas[it]
        pp = p_partida_neutral(f, beta)
        P1 = p_serie(pp, 1)
        P3 = p_serie(pp, 3)
        jugadas: list = []
        if hueco is None:
            real = None
        elif series is None:
            real = resolver_hueco(f, rng)
        else:
            reg_pi: list = []
            real = resolver_hueco(f, rng, registro=reg_pi)
            jugadas += [("playin", a, b, bo_playin, g) for a, b, g in reg_pi]

        def sust(i, real=real):
            return real if (hueco is not None and i == hueco) else i

        if ronda1 is not None:
            r1 = [(sust(a), sust(b)) for a, b in ronda1]
        else:
            bs = [[sust(i) for i in b] for b in bombos]
            r1 = sortear_ronda1(bs, region, rng)
        reg_s: list | None = [] if series is not None else None
        for t, rec in simular_una(P1, P3, r1, regla, rng, reg_s).items():
            out[it, t] = codigo[rec]
        if series is not None:
            jugadas += [("suizo", a, b, bo, g) for ronda in reg_s for a, b, bo, g in ronda]
            series.append(jugadas)
    return out


def distribucion(resultados: np.ndarray) -> np.ndarray:
    """(T, 6) probabilidad de cada récord por equipo (filas sin jugar cuentan como 0)."""
    n = len(resultados)
    return np.stack([(resultados == k).sum(axis=0) / n for k in range(len(RECORDS))], axis=1)


# ----------------------------------------------------------------------------- Pick'Em


def prob_categoria(dist_equipo: np.ndarray, cat: str, avanza_incluye_3_0: bool = False) -> float:
    d = dict(zip(RECORDS, dist_equipo, strict=True))
    if cat == "avanza":
        return d["3-1"] + d["3-2"] + (d["3-0"] if avanza_incluye_3_0 else 0.0)
    return d[cat]


def optimizar_picks(
    dist: np.ndarray, nombres: list[str], cupos: dict[str, int], avanza_incluye_3_0: bool = False
) -> list[tuple[str, str, float]]:
    """Asignación que maximiza los aciertos esperados (cada equipo, como mucho un hueco)."""
    huecos = [cat for cat, k in cupos.items() for _ in range(k)]
    M = np.array(
        [
            [prob_categoria(dist[i], c, avanza_incluye_3_0) for c in huecos]
            for i in range(len(nombres))
        ]
    )
    fil, col = linear_sum_assignment(M, maximize=True)
    orden = {c: i for i, c in enumerate(cupos)}
    picks = [(huecos[j], nombres[i], float(M[i, j])) for i, j in zip(fil, col, strict=True)]
    return sorted(picks, key=lambda x: (orden[x[0]], -x[2]))


def aciertos_por_simulacion(
    resultados: np.ndarray,
    picks: list[tuple[str, int]],
    avanza_incluye_3_0: bool = False,
) -> np.ndarray:
    """Nº de aciertos de un conjunto de picks (categoría, índice) en cada simulación."""
    total = np.zeros(len(resultados), dtype=int)
    for cat, t in picks:
        r = resultados[:, t]
        if cat == "avanza":
            ok = np.isin(r, [1, 2] + ([0] if avanza_incluye_3_0 else []))
        else:
            ok = r == RECORDS.index(cat)
        total += ok
    return total
