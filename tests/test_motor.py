import numpy as np
import pytest

from lolml.crystalball import motor as M
from lolml.features.elo import p_serie

RNG = np.random.default_rng


def _series(n, bo, p_a, seed=0):
    """n series a(0)–b(1) con ganador sorteado como el simulador (p_serie)."""
    beta = 0.0
    d = np.log(p_a / (1 - p_a))
    f = np.tile([d, 0.0], (n, 1))
    rng = RNG(seed)
    gana_a = rng.random(n) < p_serie(p_a, bo)
    por_sim = [[("suizo", 0, 1, bo, 0 if ga else 1)] for ga in gana_a]
    return M.aplanar(por_sim, f, beta)


@pytest.mark.parametrize("bo", [1, 3, 5])
def test_marcador_coherente(bo):
    s = _series(4000, bo, 0.65)
    M.sortear_marcadores(s, RNG(1))
    pt = M.expandir(s, RNG(2))
    k = (bo + 1) // 2
    assert (s.victorias_perdedor < k).all()
    for i in range(0, 4000, 397):
        m = pt.serie == i
        assert m.sum() == k + s.victorias_perdedor[i]
        assert (pt.ganador[m] == s.ganador[i]).sum() == k
        assert pt.ganador[m][-1] == s.ganador[i]  # la última la gana el ganador
        assert pt.n_en_serie[m].tolist() == list(range(m.sum()))


def test_distribucion_conjunta_igual_que_partida_a_partida():
    p = 0.62
    n = 200_000
    s = _series(n, 5, p, seed=3)
    M.sortear_marcadores(s, RNG(4))
    gana_a = s.ganador == 0
    for j in range(3):
        exacto_a = p**3 * (1 - p) ** j * [1, 3, 6][j]
        exacto_b = (1 - p) ** 3 * p**j * [1, 3, 6][j]
        assert (gana_a & (s.victorias_perdedor == j)).mean() == pytest.approx(exacto_a, abs=0.004)
        assert (~gana_a & (s.victorias_perdedor == j)).mean() == pytest.approx(exacto_b, abs=0.004)


def test_orden_de_partidas_uniforme():
    # Bo5 que acaba 3-1: la derrota del ganador cae en la partida 1, 2 o 3 por igual
    s = _series(30_000, 5, 0.5, seed=5)
    s.victorias_perdedor[:] = 1
    pt = M.expandir(s, RNG(6))
    pierde = pt.ganador != s.ganador[pt.serie]
    pos = pt.n_en_serie[pierde]
    frec = np.bincount(pos, minlength=4) / len(pos)
    np.testing.assert_allclose(frec[:3], 1 / 3, atol=0.01)
    assert frec[3] == 0


def test_mezcla_de_formatos_y_simulaciones():
    f = np.zeros((2, 4))
    por_sim = [
        [("playin", 0, 1, 5, 0), ("suizo", 2, 3, 1, 3)],
        [("suizo", 0, 2, 3, 2), ("final", 1, 3, 5, 1)],
    ]
    s = M.aplanar(por_sim, f, 0.0)
    assert s.sim.tolist() == [0, 0, 1, 1]
    assert [M.FASES[x] for x in s.fase] == ["playin", "suizo", "suizo", "final"]
    assert s.perdedor.tolist() == [1, 2, 0, 3]
    np.testing.assert_allclose(s.p, 0.5)
    M.sortear_marcadores(s, RNG(0))
    pt = M.expandir(s, RNG(0))
    assert len(pt) == int(((s.bo + 1) // 2 + s.victorias_perdedor).sum())
    assert set(pt.sim[pt.serie == 1]) == {0}


def test_p_coincide_con_la_matriz_del_simulador():
    from lolml.sim.suizo import p_partida_neutral

    f = RNG(0).normal(0, 1, (3, 5))
    por_sim = [[("suizo", 0, 4, 1, 4), ("suizo", 1, 2, 3, 1)] for _ in range(3)]
    s = M.aplanar(por_sim, f, 0.2)
    for i in range(len(s.sim)):
        pp = p_partida_neutral(f[s.sim[i]], 0.2)
        assert s.p[i] == pytest.approx(pp[s.ganador[i], s.perdedor[i]])
