import numpy as np
import pandas as pd
import pytest

from lolml.crystalball import jugadores as J

RNG = np.random.default_rng
CORTE = pd.Timestamp("2026-10-01")


def _df(n_partidas=60, seed=0):
    """Dos equipos A y B que se enfrentan; A gana el 70 %."""
    rng = RNG(seed)
    filas = []
    for g in range(n_partidas):
        fecha = CORTE - pd.Timedelta(days=int(rng.integers(1, 200)))
        gana_a = rng.random() < 0.7
        mins = float(rng.uniform(25, 40))
        for eq, gana in (("A", gana_a), ("B", not gana_a)):
            kills = rng.poisson(0.12 * mins if gana else 0.05 * mins, 5)
            for r, rol in enumerate(J.ROLES):
                filas.append(
                    dict(
                        gameid=f"g{g}",
                        date=fecha,
                        league="LCK",
                        equipo=eq,
                        teamname=eq,
                        jugador=f"{eq}{rol}",
                        rol=rol,
                        result=int(gana),
                        kills=int(kills[r]),
                        deaths=1,
                        assists=2,
                        teamkills=int(kills.sum()),
                        teamdeaths=5,
                        dano=1000.0 * mins * (1 + r),
                        cs=8.0 * mins if rol != "sup" else 1.0 * mins,
                        minutos=mins,
                    )
                )
    return pd.DataFrame(filas)


def test_encoger_va_hacia_la_media_con_pocos_datos():
    assert J._encoger(0.0, 0.0, 3.0, 30.0, 300) == pytest.approx(0.1)
    assert J._encoger(50.0, 100.0, 3.0, 30.0, 0) == pytest.approx(0.5)
    # muchos datos: casi la tasa propia
    assert J._encoger(5000.0, 10000.0, 3.0, 30.0, 300) == pytest.approx(0.5, abs=0.02)


def test_pesos_recencia():
    f = pd.Series([CORTE, CORTE - pd.Timedelta(days=90), CORTE - pd.Timedelta(days=180)])
    np.testing.assert_allclose(J.pesos_recencia(f, CORTE, 90), [1, 0.5, 0.25])


def test_ajuste_separa_victorias_y_derrotas():
    m = J.ajustar(_df(), CORTE, J.ParamsJugadores())
    assert len(m.jugadores) == 10
    i = m.indice["Amid"]
    assert m.kpm[i, 1] > 2 * m.kpm[i, 0]  # gana: más kills
    assert m.rol[i] == J.ROLES.index("mid")
    assert (m.ratio_asist >= 0).all() and (m.ratio_asist <= 1).all()
    np.testing.assert_allclose(m.cuota_muertes, 0.2, atol=0.01)


def test_plantillas_ultima_partida_en_orden_de_rol():
    df = _df()
    pl = J.plantillas(df, ["A", "B"])
    assert pl["A"] == [f"A{r}" for r in J.ROLES]
    with pytest.raises(ValueError):
        J.plantillas(df, ["Z"])


def test_stats_coherentes_en_cada_partida():
    df = _df(200)
    m = J.ajustar(df, CORTE, J.ParamsJugadores())
    ix = m.indice
    roster = np.array([[ix[f"{e}{r}"] for r in J.ROLES] for e in "AB"])
    n = 20_000
    g = RNG(2).integers(0, 2, n)
    st = J.simular_stats(m, roster, g, 1 - g, np.full(n, 32.0), RNG(3))
    # muertes de un lado = kills del otro
    np.testing.assert_array_equal(st.muertes[:, 0].sum(1), st.kills_equipo[:, 1])
    np.testing.assert_array_equal(st.muertes[:, 1].sum(1), st.kills_equipo[:, 0])
    # participación en kills ≤ 1
    part = st.kills + st.asistencias
    assert (part <= st.kills_equipo[:, :, None]).all()
    # medias cerca de las tasas ajustadas
    i = ix["Amid"]
    gana_a = g == 0
    k_a = st.kills[gana_a, 0, 2]
    assert k_a.mean() == pytest.approx(m.kpm[i, 1] * 32, rel=0.05)
    assert (st.jugador[gana_a, 0] == roster[0]).all()
    assert (st.dano > 0).all() and (st.cs > 0).all()


def test_sobredispersion_ensancha_las_colas():
    df = _df(200)
    m = J.ajustar(df, CORTE, J.ParamsJugadores())
    roster = np.arange(10).reshape(2, 5)
    n = 50_000
    g = np.zeros(n, dtype=int)
    m.r_kills[:] = 2.0
    k_disp = J.simular_stats(m, roster, g, 1 - g, np.full(n, 32.0), RNG(4)).kills
    m.r_kills[:] = 1e6
    k_pois = J.simular_stats(m, roster, g, 1 - g, np.full(n, 32.0), RNG(4)).kills
    assert k_disp.var() > 1.3 * k_pois.var()


@pytest.mark.parametrize("gamma", [0.2, 1.0, 1.8])
def test_gamma_recupera_el_exponente(gamma):
    rng = RNG(5)
    n = 20_000
    jug = rng.integers(0, 50, n)
    tasa = rng.uniform(0.05, 0.2, 50)
    mins = rng.uniform(22, 48, n)
    kills = rng.poisson(tasa[jug] * J.efectivos(mins, gamma))
    assert J._gamma(kills.astype(float), mins, jug) == pytest.approx(gamma, abs=0.1)
