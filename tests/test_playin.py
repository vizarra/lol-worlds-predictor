from collections import defaultdict

import numpy as np
import pytest

from lolml.sim.playin import doble_eliminacion, matriz_series, simular_playin

R1 = [(0, 1), (2, 3)]


def _P(f, bo=5, beta=0.0):
    return matriz_series(np.array(f, dtype=float), beta, bo)


@pytest.mark.parametrize("formato", ["A", "B"])
def test_iguales_reparten_a_partes_iguales(formato):
    c, s = doble_eliminacion(_P([0, 0, 0, 0]), R1, formato)
    np.testing.assert_allclose(c, 0.25)


@pytest.mark.parametrize("formato", ["A", "B"])
def test_suma_uno_y_cada_ronda_suma_uno(formato):
    c, s = doble_eliminacion(_P([1.2, 0.3, -0.4, 0.8]), R1, formato)
    assert c.sum() == pytest.approx(1.0)
    por_ronda = defaultdict(float)
    for (ronda, _, _), v in s.items():
        por_ronda[ronda] += v
    assert por_ronda["R1"] == pytest.approx(2.0)
    for ronda, total in por_ronda.items():
        if ronda != "R1":
            assert total == pytest.approx(1.0), ronda


def test_matriz_series_es_complementaria():
    P = _P([0.7, -0.2, 0.1, 0.0], beta=0.16)
    np.testing.assert_allclose(P + P.T, 1.0)
    np.testing.assert_allclose(np.diag(P), 0.5)


def test_dominante_gana_casi_seguro():
    c, _ = doble_eliminacion(_P([6, 0, 0, 0]), R1, "A")
    assert c[0] > 0.999


def test_formato_a_da_segunda_oportunidad():
    # En A, perder una serie no elimina: el favorito tiene más P de clasificar que en B
    P = _P([1.0, 0.0, 0.0, 0.0])
    ca, _ = doble_eliminacion(P, R1, "A")
    cb, _ = doble_eliminacion(P, R1, "B")
    assert ca[0] > cb[0]


def _monte_carlo(P, n, rng):
    gana = np.zeros(4)
    for _ in range(n):

        def serie(i, j):
            return (i, j) if rng.random() < P[i, j] else (j, i)

        w1, l1 = serie(0, 1)
        w2, l2 = serie(2, 3)
        wu, lu = serie(w1, w2)
        wl, _ = serie(l1, l2)
        wlf, _ = serie(lu, wl)
        g, _ = serie(wu, wlf)
        gana[g] += 1
    return gana / n


def test_exacto_coincide_con_monte_carlo():
    P = _P([1.0, 0.4, -0.3, 0.6])
    c, _ = doble_eliminacion(P, R1, "A")
    mc = _monte_carlo(P, 60_000, np.random.default_rng(0))
    np.testing.assert_allclose(c, mc, atol=0.01)


def test_simular_playin_promedia_muestras():
    muestras = np.array([[0.0, 0.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0]])
    c, series = simular_playin(muestras, 0.0, R1, 5, "A")
    assert c[0] == pytest.approx((0.25 + doble_eliminacion(_P([5, 0, 0, 0]), R1)[0][0]) / 2)
    pj, pg = series[("R1", 0, 1)]
    assert pj == 1.0 and 0.5 < pg < 1.0
