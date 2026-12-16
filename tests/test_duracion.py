import numpy as np
import pandas as pd
import pytest

from lolml.crystalball import duracion as D
from lolml.crystalball import internacionales as I

RNG = np.random.default_rng


def _datos(n=20_000, coef=(3.47, -0.04, -0.01), sigma=0.15, sigma_ev=0.0, seed=0):
    rng = RNG(seed)
    dw = rng.normal(0.3, 0.8, n)
    evento = np.where(np.arange(n) < n // 2, "", (np.arange(n) % 20).astype(str))
    efecto = {e: rng.normal(0, sigma_ev) for e in np.unique(evento)}
    u = np.array([0.0 if e == "" else efecto[e] for e in evento])
    y = coef[0] + coef[1] * dw + coef[2] * dw**2 + u + rng.normal(0, sigma, n)
    fecha = pd.Timestamp("2026-06-01")
    return pd.DataFrame({"dw": dw, "minutos": np.exp(y), "evento": evento, "date": fecha})


def test_ajuste_recupera_los_coeficientes():
    md = D.ajustar(_datos())
    np.testing.assert_allclose(md.coef, [3.47, -0.04, -0.01], atol=0.005)
    assert md.residuos.std() == pytest.approx(0.15, abs=0.005)
    assert md.sigma_evento < 0.01  # sin efecto de torneo


def test_sigma_evento_recupera_el_efecto_de_torneo():
    md = D.ajustar(_datos(sigma_ev=0.04))
    assert md.sigma_evento == pytest.approx(0.04, abs=0.015)


def test_mas_diferencia_de_fuerza_partidas_mas_cortas():
    md = D.ajustar(_datos())
    corta = D.muestrear(md, np.full(50_000, 2.0), RNG(1))
    igualada = D.muestrear(md, np.full(50_000, 0.0), RNG(1))
    assert np.median(corta) < np.median(igualada)
    assert md.mediana(2.0) == pytest.approx(np.median(corta), rel=0.01)


def test_efecto_de_torneo_comun_a_sus_partidas():
    md = D.ajustar(_datos(sigma_ev=0.05))
    md.sigma_evento = 0.05
    sim = np.repeat(np.arange(400), 100)
    m = D.muestrear(md, np.zeros(len(sim)), RNG(2), sim)
    medias = pd.Series(np.log(m)).groupby(sim).mean()
    # var entre torneos ≈ σ_evento² + σ²/100
    esperado = 0.05**2 + md.residuos.var() / 100
    assert medias.var() == pytest.approx(esperado, rel=0.25)


def test_preparar_sin_fuga_y_con_internacionales(con_real):
    from lolml.models import backtest as B

    P = B.cargar_partidas(con_real)
    minutos = con_real.execute(
        "SELECT gameid, any_value(gamelength) / 60.0 AS minutos FROM oe_team GROUP BY gameid"
    ).df()
    corte = pd.Timestamp("2026-10-11")
    d = D.preparar(P, minutos, corte, B.cargar_params_bt(), 3)
    assert (d["date"] < corte).all()
    assert d["dw"].notna().all() and len(d) > 3000
    ev = set(d.loc[d["evento"] != "", "evento"])
    assert {"WLDs 2025", "MSI 2026", "EWC 2026"} <= ev and "WLDs 2026" not in ev


# ----------------------------------------------------------------------------- internacionales


def _partidas_sinteticas():
    filas = []
    # clasificatorio regional en abril (sin cruces), evento en julio con cruces
    for k, (fecha, inter) in enumerate(
        [
            ("2026-04-10", False),
            ("2026-04-11", False),
            ("2026-07-15", True),
            ("2026-07-16", False),
            ("2026-07-22", True),
        ]
    ):
        filas.append(
            {
                "gameid": f"g{k}",
                "league": "EWC",
                "year": 2026,
                "date": pd.Timestamp(fecha),
                "internacional": inter,
            }
        )
    filas.append(
        {
            "gameid": "q",
            "league": "WLDs",
            "year": 2026,
            "date": pd.Timestamp("2026-09-17"),
            "internacional": False,
        }
    )
    return pd.DataFrame(filas)


def test_eventos_ultimo_bloque_y_con_cruces():
    ev = I.eventos(_partidas_sinteticas(), pd.Timestamp("2026-10-11"), 2023)
    assert sorted(ev["gameid"]) == ["g2", "g3", "g4"]  # sin el clasificatorio de abril
    assert set(ev["evento"]) == {"EWC 2026"}  # WLDs 2026 (solo clasificatorio) fuera
    antes = I.eventos(_partidas_sinteticas(), pd.Timestamp("2026-07-16"), 2023)
    assert sorted(antes["gameid"]) == ["g2"]  # nada posterior al corte


def test_p_alguna():
    N = np.array([0, 10, 100, 1000])
    p = I.p_alguna(13, 791, N)
    assert p[0] == pytest.approx(0) and np.all(np.diff(p) > 0)
    # cerca de 1 − (1 − k/n)^N cuando hay muchos datos
    assert I.p_alguna(1300, 79_100, np.array([100]))[0] == pytest.approx(
        1 - (1 - 1300 / 79_100) ** 100, abs=0.01
    )
    # con 0 de n la probabilidad no es 0 (Jeffreys)
    assert 0 < I.p_alguna(0, 300, np.array([100]))[0] < 0.3


def test_conteos_reales(con_real):
    from lolml.models import backtest as B

    P = B.cargar_partidas(con_real)
    ev = I.eventos(P, pd.Timestamp("2026-10-11"), 2023)
    t = I.conteos(con_real, ev, 15, 450).set_index("evento")
    assert t.loc["WLDs 2025", "partidas"] == 84
    assert t.loc["WLDs 2025", "partidas_kills"] == 0 and t.loc["WLDs 2025", "max_kills"] == 14
    assert t.loc["EWC 2026", "partidas"] == 51  # sin los clasificatorios de abril–junio
    assert t["partidas"].sum() == 791


def test_efecto_worlds_y_por_anio():
    d = _datos(seed=3)
    rng = RNG(4)
    d["evento"] = np.where(
        d["evento"] == "", "", np.where(rng.random(len(d)) < 0.3, "WLDs 2025", "MSI 2025")
    )
    d.loc[d["evento"] != "", "date"] = pd.Timestamp("2025-06-01")
    worlds = d["evento"].str.startswith("WLDs")
    anio25 = d["date"].dt.year == 2025
    d["minutos"] *= np.exp(0.04 * worlds - 0.02 * anio25)
    md = D.ajustar(d)
    assert md.efecto_worlds == pytest.approx(0.04, abs=0.008)
    assert md.efectos_anio[2025] == pytest.approx(-0.02, abs=0.008)
    assert md.mediana(0.0, worlds=True) > md.mediana(0.0)


def test_poisson_worlds_con_ceros_en_worlds():
    t = pd.DataFrame(
        {
            "evento": ["MSI 2025", "WLDs 2025", "MSI 2026", "EWC 2026"],
            "partidas": [80, 84, 71, 51],
            "partidas_kills": [2, 0, 2, 3],
        }
    )
    r = I.poisson_worlds(t, "partidas_kills", 2026, n_muestras=4000)
    assert r["coef"]["Worlds"][0] < 0  # 0 casos en Worlds: efecto negativo
    assert np.isfinite(r["tasa"]).all() and r["ess"] > 500
    p = I.p_alguna_muestras(r["tasa"], np.full(500, 100.0))
    assert 0 < p.mean() < 1


def test_max_kills_nb_desplazada_recupera_parametros():
    rng = RNG(11)
    n = 6000
    d = pd.DataFrame(
        {
            "evento": np.where(rng.random(n) < 0.4, "WLDs 2026", "MSI 2026"),
            "date": pd.Timestamp("2026-07-01"),
            "dw": rng.normal(0.3, 0.8, n),
        }
    )
    mu = np.exp(1.7 - 0.1 * d["evento"].str.startswith("WLDs") - 0.05 * d["dw"])
    r = 30.0
    d["max_kills"] = 3 + rng.negative_binomial(r, r / (r + mu))
    m = I.ajustar_max_kills(d, 2026)
    assert m["c"] == 3
    assert m["coef"][1] == pytest.approx(-0.1, abs=0.04)
    assert m["coef"][2] == pytest.approx(-0.05, abs=0.03)
    p = I.p_max_supera(m, np.zeros(3), True, 15)
    assert p[0] < I.p_max_supera(m, np.zeros(1), False, 15)[0]
    assert (
        I.p_max_supera(m, np.zeros(1), False, 12)[0] > I.p_max_supera(m, np.zeros(1), False, 15)[0]
    )
