from collections import Counter

import numpy as np
import pytest

from lolml.features.elo import p_serie
from lolml.sim import suizo as S

RNG = np.random.default_rng
ESPERADO = {"3-0": 2, "3-1": 3, "3-2": 3, "2-3": 3, "1-3": 3, "0-3": 2}
RONDA1 = [(0, 15), (1, 14), (2, 13), (3, 12), (4, 11), (5, 10), (6, 9), (7, 8)]
FUERZAS = np.linspace(1.5, -1.5, 16)


def _matrices(f, beta=0.15):
    pp = S.p_partida_neutral(f, beta)
    return p_serie(pp, 1), p_serie(pp, 3)


@pytest.mark.parametrize("seed", range(30))
def test_cada_simulacion_reparte_2_3_3_3_3_2(seed):
    P1, P3 = _matrices(FUERZAS)
    rec = S.simular_una(P1, P3, RONDA1, S.regla_bo("plan"), RNG(seed))
    cuenta = Counter(f"{v}-{d}" for v, d in rec.values())
    assert cuenta == ESPERADO


def test_probabilidades_esperadas_suman_2_3_3_3_3_2():
    f = np.tile(FUERZAS, (2000, 1))
    res = S.simular_suizo(f, 0.15, S.regla_bo("plan"), RNG(0), ronda1=RONDA1)
    dist = S.distribucion(res)
    np.testing.assert_allclose(dist.sum(axis=0), list(ESPERADO.values()))
    np.testing.assert_allclose(dist.sum(axis=1), 1.0)


@pytest.mark.parametrize("seed", range(30))
def test_sin_revanchas_y_ronda1_respetada(seed):
    P1, P3 = _matrices(FUERZAS)
    registro = []
    S.simular_una(P1, P3, RONDA1, S.regla_bo("plan"), RNG(seed), registro)
    assert [(a, b) for a, b, _, _ in registro[0]] == RONDA1
    cruces = [frozenset((a, b)) for ronda in registro for a, b, _, _ in ronda]
    assert len(cruces) == len(set(cruces))
    assert len(registro) == 5


def test_regla_bo_plan():
    r = S.regla_bo("plan")
    assert [r(0, 0), r(1, 0), r(1, 1), r(2, 0), r(0, 2), r(2, 1), r(2, 2)] == [1, 1, 1, 3, 3, 3, 3]


def test_bo_del_registro_sigue_la_regla():
    P1, P3 = _matrices(FUERZAS)
    registro = []
    S.simular_una(P1, P3, RONDA1, S.regla_bo("plan"), RNG(1), registro)
    assert all(bo == 1 for _, _, bo, _ in registro[0])  # ronda 1: todos 0-0
    assert all(bo == 3 for _, _, bo, _ in registro[4])  # ronda 5: todos 2-2


def test_p_serie_coherente_con_bo1_y_bo3():
    # Bo3 simulado partida a partida == p_serie(p, 3); Bo1 == p
    rng = RNG(5)
    p = 0.62
    juegos = rng.random((200_000, 3)) < p
    gana_bo3 = (juegos.sum(axis=1) >= 2).mean()
    assert gana_bo3 == pytest.approx(p_serie(p, 3), abs=0.005)
    # y el simulador usa esas matrices: P3 complementaria y más extrema que P1
    P1, P3 = _matrices(FUERZAS)
    np.testing.assert_allclose(P3 + P3.T, 1.0)
    fav = P1 > 0.5
    assert (P3[fav] > P1[fav]).all()


def test_bo3_favorece_al_favorito_frente_a_bo1():
    f = np.tile(FUERZAS, (3000, 1))
    a = S.distribucion(S.simular_suizo(f, 0.0, S.regla_bo("bo1"), RNG(2), ronda1=RONDA1))
    b = S.distribucion(S.simular_suizo(f, 0.0, S.regla_bo("bo3"), RNG(2), ronda1=RONDA1))
    assert b[0, :3].sum() > a[0, :3].sum()


def test_emparejar_evita_revancha_cuando_es_posible():
    jugados = {frozenset((0, 1)), frozenset((2, 3))}
    for seed in range(50):
        pares = S.emparejar([0, 1, 2, 3], jugados, RNG(seed))
        assert all(frozenset(p) not in jugados for p in pares)


def test_sorteo_ronda1_sin_misma_region_y_por_bombos():
    bombos = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]
    region = ["LCK", "LPL", "LEC", "LCS"] * 4  # mismo índice de bombo = misma región
    for seed in range(30):
        pares = S.sortear_ronda1(bombos, region, RNG(seed))
        assert len(pares) == 8
        for a, b in pares[:4]:
            assert a in bombos[0] and b in bombos[3]
        for a, b in pares[4:]:
            assert a in bombos[1] and b in bombos[2]
        assert all(region[a] != region[b] for a, b in pares)


def test_hueco_del_playin_lo_ocupa_un_solo_equipo():
    f = np.tile(np.linspace(1, -1, 19), (500, 1))
    # 99 = hueco del ganador del Play-In; 15..18 son los candidatos
    r1 = [(0, 99), (1, 14), (2, 13), (3, 12), (4, 11), (5, 10), (6, 9), (7, 8)]
    candidatos = [15, 16, 17, 18]

    def resolver(fila, rng):
        return candidatos[rng.integers(4)]

    res = S.simular_suizo(f, 0.0, S.regla_bo("plan"), RNG(0), r1, None, None, resolver, 99)
    jugaron = (res[:, candidatos] >= 0).sum(axis=1)
    assert (jugaron == 1).all()
    assert ((res >= 0).sum(axis=1) == 16).all()


def test_optimizador_respeta_cupos_y_aciertos_esperados():
    f = np.tile(FUERZAS, (3000, 1))
    res = S.simular_suizo(f, 0.15, S.regla_bo("plan"), RNG(3), ronda1=RONDA1)
    dist = S.distribucion(res)
    nombres = [f"E{i}" for i in range(16)]
    cupos = {"3-0": 2, "0-3": 2, "avanza": 5}
    picks = S.optimizar_picks(dist, nombres, cupos)
    assert Counter(c for c, _, _ in picks) == Counter(cupos)
    assert len({e for _, e, _ in picks}) == 9
    assert {e for c, e, _ in picks if c == "3-0"} == {"E0", "E1"}
    assert {e for c, e, _ in picks if c == "0-3"} == {"E15", "E14"}
    hits = S.aciertos_por_simulacion(res, [(c, nombres.index(e)) for c, e, _ in picks])
    assert hits.mean() == pytest.approx(sum(p for _, _, p in picks))


def _resolver_playin(fila, rng, registro=None):
    from lolml.sim.playin import ganador_aleatorio, matriz_series

    pi = [15, 16, 17, 18]
    P = matriz_series(fila[pi], 0.1, 5)
    reg = [] if registro is not None else None
    g = ganador_aleatorio(P, [(0, 1), (2, 3)], rng, "A", reg)
    if registro is not None:
        registro += [(pi[a], pi[b], pi[w]) for a, b, w in reg]
    return pi[g]


def test_registrar_series_no_cambia_los_resultados_y_cuadra():
    f = np.tile(np.linspace(1, -1, 19), (300, 1)) + RNG(9).normal(0, 0.3, (300, 19))
    r1 = [(0, 99), (1, 14), (2, 13), (3, 12), (4, 11), (5, 10), (6, 9), (7, 8)]
    args = (f, 0.1, S.regla_bo("plan"))
    sin = S.simular_suizo(*args, RNG(4), r1, None, None, _resolver_playin, 99)
    series: list = []
    con = S.simular_suizo(*args, RNG(4), r1, None, None, _resolver_playin, 99, series=series)
    np.testing.assert_array_equal(sin, con)
    assert len(series) == 300
    for it, jugadas in enumerate(series):
        pi = [s for s in jugadas if s[0] == "playin"]
        assert len(pi) == 6 and all(bo == 5 for _, _, _, bo, _ in pi)  # formato A
        victorias, derrotas = Counter(), Counter()
        for fase, a, b, _bo, g in jugadas:
            if fase == "suizo":
                victorias[g] += 1
                derrotas[b if g == a else a] += 1
        for t in range(19):
            if con[it, t] >= 0:
                v, d = S.RECORDS[con[it, t]].split("-")
                assert (victorias[t], derrotas[t]) == (int(v), int(d))


def test_playin_de_una_sola_serie():
    from lolml.sim.playin import ganador_aleatorio

    P = np.array([[0.5, 1.0], [0.0, 0.5]])
    reg: list = []
    assert ganador_aleatorio(P, [(0, 1)], RNG(0), registro=reg) == 0
    assert reg == [(0, 1, 0)]
