import numpy as np
import pandas as pd
import pytest

from lolml.crystalball import campeones as Ch

RNG = np.random.default_rng


def _modelo(C=60, seed=0):
    rng = RNG(seed)
    tasa = np.sort(rng.uniform(0.01, 0.6, C))[::-1]
    return Ch.ModeloCampeones(
        campeones=[f"C{i}" for i in range(C)],
        tasa_pick=tasa,
        tasa_ban=tasa[::-1].copy(),
        winrate=np.linspace(0.3, 0.7, C),
        muertes_pm=np.full((C, 2), 0.08),
        tau=1.0,
    )


def _estructura(n_series=300, largo=5):
    serie = np.repeat(np.arange(n_series), largo)
    n_en = np.tile(np.arange(largo), n_series)
    return serie, n_en


def test_draft_valido_y_fearless():
    m = _modelo()
    serie, n_en = _estructura()
    d = Ch.simular_draft(m, serie, n_en, np.full(len(serie), 30.0), RNG(1))
    for g in range(len(serie)):
        assert len(set(d.picks[g])) == 10 and len(set(d.bans[g])) == 10
        assert not set(d.picks[g]) & set(d.bans[g])
    for s in range(300):
        p = d.picks[serie == s].ravel()
        assert len(set(p)) == len(p)  # nadie repite en la serie
        b = d.bans[serie == s]
        for k in range(1, 5):  # no se banea lo ya elegido
            assert not set(b[k]) & set(d.picks[serie == s][:k].ravel())


def test_sin_fearless_se_repiten():
    m = _modelo()
    serie, n_en = _estructura()
    d = Ch.simular_draft(m, serie, n_en, np.full(len(serie), 30.0), RNG(1), fearless=False)
    reps = sum(len(set(d.picks[serie == s].ravel())) < 50 for s in range(300))
    assert reps > 250


def test_tasas_y_winrate_se_notan():
    m = _modelo()
    serie, n_en = np.arange(20_000), np.zeros(20_000, dtype=int)
    d = Ch.simular_draft(m, serie, n_en, np.full(20_000, 30.0), RNG(2))
    frec = np.bincount(d.picks.ravel(), minlength=60)
    assert frec[:10].sum() > 2 * frec[-10:].sum()  # más tasa, más picks
    gana = np.bincount(d.picks[:, :5].ravel(), minlength=60)
    wr = gana / np.maximum(frec, 1)
    assert wr[-15:].mean() > wr[:15].mean() + 0.1  # el winrate inclina el bando


def test_tau_concentra():
    m = _modelo(C=400)
    serie, n_en = _estructura(5, 5)
    alto = Ch.distintos_simulados(m, serie, n_en, 2.0, 30, RNG(3)).mean()
    bajo = Ch.distintos_simulados(m, serie, n_en, 0.5, 30, RNG(3)).mean()
    assert bajo > alto


def test_peso_parche():
    p = pd.Series(["16.20", "16.17", "16.14", "15.20"])
    w = Ch.peso_parche(p, "16.20", 3.0)
    np.testing.assert_allclose(w[:3], [1, 0.5, 0.25])
    assert w[3] < 1e-3


def test_ajustar_con_datos_sinteticos():
    picks = pd.DataFrame(
        {
            "gameid": ["g1"] * 2 + ["g2"] * 2,
            "date": pd.Timestamp("2026-09-01"),
            "patch": "16.20",
            "champion": ["Azir", "Teemo", "Azir", "Varus"],
            "result": [1, 0, 0, 1],
            "deaths": [1, 5, 3, 2],
            "minutos": [30.0] * 4,
        }
    )
    bans = pd.DataFrame(
        {
            "gameid": ["g1", "g2"],
            "date": pd.Timestamp("2026-09-01"),
            "patch": "16.20",
            "champion": ["Varus", "Orianna"],
        }
    )
    m = Ch.ajustar(picks, bans, "16.20", Ch.ParamsCampeones(prior_winrate=0))
    ix = m.indice
    assert m.tasa_pick[ix["Azir"]] == pytest.approx(1.0)
    assert m.tasa_ban[ix["Orianna"]] == pytest.approx(0.5)
    assert m.winrate[ix["Azir"]] == pytest.approx(0.5)
    assert set(m.campeones) == {"Azir", "Teemo", "Varus", "Orianna"}
    assert m.winrate[ix["Orianna"]] == 0.5  # solo baneado


def test_estructura_real_y_fearless(con_real):
    est = Ch.estructura_real(con_real, "MSI", "2026-06-01", "2026-07-31")
    assert est.partidas == 71 and est.distintos == 101
    assert est.series_con_repeticion == 0  # Fearless
    antes = Ch.estructura_real(con_real, "MSI", "2024-05-01", "2024-05-20")
    assert antes.series_con_repeticion > 0  # 2024: sin Fearless
    picks, bans = Ch.cargar(con_real, pd.Timestamp("2026-06-01"))
    m = Ch.ajustar(picks, bans, "16.13", Ch.ParamsCampeones())
    sim = Ch.distintos_simulados(m, est.serie, est.n_en_serie, 1.2, 30, RNG(0)).mean()
    assert sim == pytest.approx(est.distintos, rel=0.06)


def test_es_bo1():
    serie = np.array([0, 1, 1, 2, 3, 3, 3])
    assert Ch.es_bo1(serie).tolist() == [True, False, False, True, False, False, False]


def test_tau_por_partida_concentra_solo_esas_partidas():
    m = _modelo(C=400)
    n = 4000
    serie, n_en = np.arange(n), np.zeros(n, dtype=int)
    tau = np.where(np.arange(n) < n // 2, 3.0, 0.5)
    d = Ch.simular_draft(m, serie, n_en, np.full(n, 30.0), RNG(4), tau=tau)
    distintos = [len(np.unique(d.picks[sl])) for sl in (slice(0, n // 2), slice(n // 2, n))]
    assert distintos[0] < distintos[1]


def _referencia(C, n_series, largo, seed):
    m = _modelo(C=C, seed=seed)
    serie = np.repeat(np.arange(n_series), largo)
    n_en = np.tile(np.arange(largo), n_series)
    est = Ch.Estructura(serie, n_en, len(serie), 0, 0)
    return m, est


def test_calibrar_dos_tau_recupera_los_de_la_simulacion():
    # referencias sintéticas generadas con τ_serie = 1.2 y τ_bo1 = 2.0
    refs = []
    for C, ns, largo, seed in ((300, 12, 3, 1), (300, 30, 1, 2), (300, 8, 5, 3)):
        m, est = _referencia(C, ns, largo, seed)
        real = Ch.distintos_simulados(m, est.serie, est.n_en_serie, 1.2, 200, RNG(9), tau_bo1=2.0)
        est.distintos = int(round(real.mean()))
        refs.append((m, est))
    cal = Ch.calibrar_tau(refs, np.array([1.0, 1.2, 1.4]), np.array([1.0, 2.0, 3.0]), n_rep=80)
    assert (cal.tau, cal.tau_bo1) == (1.2, 2.0)
    assert np.isfinite(cal.loo).all() and cal.sigma_modelo >= 0
    # dejando fuera una referencia sin Bo1, la otra Bo1 sigue identificando τ_bo1
    for e in (0, 2):
        assert abs(cal.loo[e] - cal.reales[e]) < 4


def test_sin_bo1_tau_bo1_igual_a_tau():
    refs = [_referencia(300, 10, 3, s) for s in (1, 2)]
    for _m, est in refs:
        est.distintos = 80
    cal = Ch.calibrar_tau(refs, np.array([1.0, 1.2]), np.array([1.0, 3.0]), n_rep=20)
    assert cal.tau_bo1 == cal.tau
