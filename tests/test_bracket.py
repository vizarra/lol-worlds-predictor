from collections import Counter
from itertools import product

import numpy as np
import pytest

from lolml.sim import bracket as K
from lolml.sim import suizo as S

RNG = np.random.default_rng
T30, T31, T32 = [0, 1], [2, 3, 4], [5, 6, 7]
CUARTOS = [(0, 7), (2, 3), (1, 6), (4, 5)]
FUERZAS = np.linspace(1.5, -1.5, 8)


def _exacto(P, cuartos):
    """P(campeón) exacta por enumeración de los 2^7 resultados."""
    out = np.zeros(len(P))
    for bits in product([0, 1], repeat=7):
        q = [par[b] for par, b in zip(cuartos, bits[:4], strict=True)]
        prob = np.prod([P[w, par[1 - b]] for par, w, b in zip(cuartos, q, bits[:4], strict=True)])
        s1 = (q[0], q[1])[bits[4]]
        s2 = (q[2], q[3])[bits[5]]
        c = (s1, s2)[bits[6]]
        prob *= P[s1, q[1] if s1 == q[0] else q[0]] * P[s2, q[3] if s2 == q[2] else q[2]]
        prob *= P[c, s2 if c == s1 else s1]
        out[c] += prob
    return out


@pytest.mark.parametrize("seed", range(30))
def test_sorteo_cuartos_respeta_las_reglas(seed):
    q = K.sortear_cuartos(T30, T31, T32, RNG(seed))
    assert sorted(t for par in q for t in par) == list(range(8))
    rivales_3_0 = [b if a in T30 else a for a, b in q if a in T30 or b in T30]
    assert len(rivales_3_0) == 2 and set(rivales_3_0) <= set(T32)
    # mitades opuestas: un 3-0 en Q1/Q2 y el otro en Q3/Q4
    mitad = [i // 2 for i, par in enumerate(q) for t in par if t in T30]
    assert sorted(mitad) == [0, 1]


def test_sorteo_cuartos_uniforme_y_mitades_libres():
    n = 6000
    rng = RNG(0)
    rival = Counter()
    misma_mitad = 0
    for _ in range(n):
        q = K.sortear_cuartos(T30, T31, T32, rng, mitades_opuestas=False)
        rival.update(t for par in q if set(par) & set(T30) for t in par if t in T32)
        mitad = [i // 2 for i, par in enumerate(q) for t in par if t in T30]
        misma_mitad += mitad[0] == mitad[1]
    for t in T32:  # cada 3-2 se cruza con un 3-0 con prob. 2/3
        assert rival[t] / n == pytest.approx(2 / 3, abs=0.03)
    assert misma_mitad / n == pytest.approx(1 / 3, abs=0.03)


def test_numero_de_sorteos_validos():
    assert len(K.sorteos_validos(T30, T31, T32)) == 6 * 3


def test_sorteo_sin_misma_region():
    region = ["LCK", "LPL", "LCK", "LPL", "LEC", "LPL", "LCK", "LEC"]
    validos = K.sorteos_validos(T30, T31, T32, region, misma_region=False)
    assert 0 < len(validos) < 18
    rng = RNG(1)
    for _ in range(200):
        q = K.sortear_cuartos(T30, T31, T32, rng, region, misma_region=False)
        assert all(region[a] != region[b] for a, b in q)


def test_sorteo_imposible_sin_misma_region():
    with pytest.raises(ValueError):
        K.sortear_cuartos(T30, T31, T32, RNG(0), ["LCK"] * 8, misma_region=False)


def test_sorteo_exige_2_3_3():
    with pytest.raises(ValueError):
        K.sorteos_validos([0], [1, 2, 3, 4], [5, 6, 7])


def test_cuadro_determinista_gana_el_mas_fuerte():
    P = np.triu(np.ones((8, 8)), 1)  # i < j: i gana siempre
    g = K.jugar_cuadro(P, CUARTOS, RNG(0))
    assert g.tolist() == [0, 2, 1, 4, 0, 1, 0]


@pytest.mark.parametrize("seed", range(20))
def test_cuadro_coherente(seed):
    P = K.matriz_bo(FUERZAS, 0.15)
    g = K.jugar_cuadro(P, CUARTOS, RNG(seed))
    for (a, b), w in zip(CUARTOS, g[:4], strict=True):
        assert w in (a, b)
    assert g[4] in g[:2] and g[5] in g[2:4] and g[6] in g[4:6]


def test_campeon_coincide_con_el_exacto():
    P = K.matriz_bo(FUERZAS, 0.15)
    f = np.tile(FUERZAS, (40_000, 1))
    cruces, gan = K.simular_cuadro(f, 0.15, RNG(3), cuartos=CUARTOS)
    pr = K.prob_rondas(cruces, gan, 8)
    np.testing.assert_allclose(pr[:, 3], _exacto(P, CUARTOS), atol=0.01)
    np.testing.assert_allclose(pr[:, 0], 1.0)
    np.testing.assert_allclose(pr.sum(axis=0), [8, 4, 2, 1])


def test_encadenado_con_la_fase_suiza():
    fuerzas = np.tile(np.linspace(1.5, -1.5, 16), (300, 1))
    ronda1 = [(i, 15 - i) for i in range(8)]
    rng = RNG(5)
    res = S.simular_suizo(fuerzas, 0.15, S.regla_bo("plan"), rng, ronda1=ronda1)
    cruces, gan = K.simular_cuadro(fuerzas, 0.15, rng, resultados=res)
    for r, q in zip(res, cruces, strict=True):
        assert sorted(q.ravel().tolist()) == np.flatnonzero(r <= 2).tolist()
        for i in (0, 2):  # mitades opuestas: los 3-0 en Q1 y Q3
            assert r[q[i]].min() == 0 and r[q[i]].max() == 2
    pr = K.prob_rondas(cruces, gan, 16)
    np.testing.assert_allclose(pr.sum(axis=0), [8, 4, 2, 1])


def test_128_cuadros_coherentes_y_distintos():
    todos = K.cuadros_coherentes(CUARTOS)
    assert todos.shape == (128, 7)
    assert len({tuple(c) for c in todos}) == 128
    for c in todos:
        assert c[4] in c[:2] and c[5] in c[2:4] and c[6] in c[4:6]


def test_pesos_casillas():
    peso = K.pesos_casillas({"cuartos": 1, "semis": 2, "final": 4})
    assert peso.tolist() == [1, 1, 1, 1, 2, 2, 4]
    with pytest.raises(ValueError):
        K.pesos_casillas({"cuartos": 1})


def _simular(n=20_000, seed=2):
    f = np.tile(FUERZAS, (n, 1)) + RNG(seed).normal(0, 0.5, (n, 8))
    return K.simular_cuadro(f, 0.15, RNG(seed + 1), cuartos=CUARTOS)


def test_optimizador_solo_final_elige_el_campeon_mas_frecuente():
    _, gan = _simular()
    mejores, media, _ = K.optimizar_cuadro(gan, CUARTOS, {"cuartos": 0, "semis": 0, "final": 1})
    frec = np.bincount(gan[:, 6], minlength=8) / len(gan)
    assert mejores[0][6] == frec.argmax()
    assert media[0] == pytest.approx(frec.max())
    # desempate: en las casillas que no puntúan, el favorito de cada cruce
    for i, (a, b) in enumerate(CUARTOS):
        if a not in mejores[0][4:] and b not in mejores[0][4:]:
            assert mejores[0][i] == (a if (gan[:, i] == a).mean() >= 0.5 else b)


def test_optimizador_solo_cuartos_elige_el_favorito_de_cada_cruce():
    _, gan = _simular()
    mejores, media, _ = K.optimizar_cuadro(gan, CUARTOS, {"cuartos": 1, "semis": 0, "final": 0})
    esperado = 0.0
    for i, (a, b) in enumerate(CUARTOS):
        pa = (gan[:, i] == a).mean()
        assert mejores[0][i] == (a if pa >= 0.5 else b)
        esperado += max(pa, 1 - pa)
    assert media[0] == pytest.approx(esperado)


def test_optimizador_coincide_con_la_media_de_puntos():
    _, gan = _simular(n=5000)
    puntos = {"cuartos": 1, "semis": 2, "final": 3}
    mejores, media, pts_mejor = K.optimizar_cuadro(gan, CUARTOS, puntos)
    assert np.all(np.diff(media) <= 1e-12)
    peso = K.pesos_casillas(puntos)
    directo = K.puntos_por_simulacion(gan, mejores[:1], peso)[:, 0]
    np.testing.assert_allclose(directo, pts_mejor)
    assert pts_mejor.mean() == pytest.approx(media[0])


def test_registrar_series_del_cuadro_no_cambia_nada():
    f = np.tile(FUERZAS, (200, 1)) + RNG(1).normal(0, 0.3, (200, 8))
    c1, g1 = K.simular_cuadro(f, 0.15, RNG(2), cuartos=CUARTOS)
    previas = [[("suizo", 0, 1, 1, 0)] for _ in range(200)]
    c2, g2 = K.simular_cuadro(f, 0.15, RNG(2), cuartos=CUARTOS, series=previas)
    np.testing.assert_array_equal(g1, g2)
    np.testing.assert_array_equal(c1, c2)
    for it, jugadas in enumerate(previas):
        assert jugadas[0][0] == "suizo" and len(jugadas) == 8
        fases = [s[0] for s in jugadas[1:]]
        assert fases == ["cuartos"] * 4 + ["semis"] * 2 + ["final"]
        assert [s[4] for s in jugadas[1:]] == g2[it].tolist()
        assert all(s[3] == 5 for s in jugadas[1:])
