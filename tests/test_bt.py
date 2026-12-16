import numpy as np
import pandas as pd
import pytest

from lolml.models import bt as BT

CORTE = pd.Timestamp("2025-01-01")


def _sintetico(seed=0, n=3000):
    """Dos ligas: K (fuerte) y M (débil), 4 equipos cada una, con cruces internacionales."""
    rng = np.random.default_rng(seed)
    fuerza = {
        "K1": 1.0,
        "K2": 0.5,
        "K3": 0.0,
        "K4": -0.5,
        "M1": 0.5,
        "M2": 0.0,
        "M3": -0.5,
        "M4": -1.0,
    }
    nivel = {"K": 1.0, "M": -1.0}
    lin = {e: e[0] for e in fuerza}
    filas = []
    for i in range(n):
        inter = rng.random() < 0.3
        if inter:
            a, b = rng.choice(["K1", "K2", "K3", "K4"]), rng.choice(["M1", "M2", "M3", "M4"])
            if rng.random() < 0.5:
                a, b = b, a
        else:
            liga = rng.choice(["K", "M"])
            a, b = rng.choice([f"{liga}{j}" for j in range(1, 5)], 2, replace=False)
        d = fuerza[a] - fuerza[b] + 0.15 + (nivel[lin[a]] - nivel[lin[b]] if inter else 0)
        filas.append(
            {
                "gameid": f"g{i}",
                "date": CORTE - pd.Timedelta(days=int(rng.integers(1, 700))),
                "blue": a,
                "red": b,
                "linaje_blue": lin[a],
                "linaje_red": lin[b],
                "internacional": inter,
                "blue_win": int(rng.random() < 1 / (1 + np.exp(-d))),
            }
        )
    return pd.DataFrame(filas)


DATOS = _sintetico()
PARAMS = BT.ParamsBT(vida_media=10_000, C=10.0, peso_internacional=1.0)


@pytest.fixture(scope="module")
def modelo():
    return BT.ajustar(DATOS, CORTE, PARAMS)


def test_recupera_orden_y_nivel_de_liga(modelo):
    f = {e: modelo.fuerza(e) for e in ["K1", "K2", "K3", "K4", "M1", "M2", "M3", "M4"]}
    assert f["K1"] > f["K2"] > f["K3"] > f["K4"]
    assert f["M1"] > f["M2"] > f["M3"] > f["M4"]
    # el peor de K (−0.5+1) es mejor que el mejor de M (0.5−1)
    assert f["K4"] > f["M1"]
    assert 0.05 < modelo.beta < 0.3


def test_p_partida_simetrica(modelo):
    for a, b in [("K1", "M1"), ("K3", "K2"), ("M4", "K4")]:
        assert modelo.p_partida(a, b) + modelo.p_partida(b, a) == pytest.approx(1.0)
        assert modelo.p_partida(a, b, "azul") + modelo.p_partida(b, a, "rojo") == pytest.approx(1.0)
    assert modelo.p_partida("K1", "K1") == pytest.approx(0.5)


def test_lambda_solo_en_partidas_internacionales():
    X, cols = BT.disenar(DATOS.head(200))
    idx = {c: i for i, c in enumerate(cols)}
    lam = X[:, [idx["lin:K"], idx["lin:M"]]].toarray()
    inter = DATOS.head(200)["internacional"].to_numpy()
    assert (np.abs(lam[~inter]).sum(axis=1) == 0).all()
    assert (np.abs(lam[inter]).sum(axis=1) == 2).all()
    assert (X[:, idx[BT.BETA]].toarray() == 1).all()


def test_no_usa_partidas_en_o_tras_el_corte(modelo):
    futuro = DATOS.copy()
    futuro["date"] = CORTE + pd.Timedelta(days=5)
    futuro["blue_win"] = 1 - futuro["blue_win"]
    otro = BT.ajustar(pd.concat([DATOS, futuro]), CORTE, PARAMS)
    np.testing.assert_allclose(otro.coef, modelo.coef)


def test_pesos_decaen_y_premian_internacionales():
    p = BT.ParamsBT(vida_media=100, C=1, peso_internacional=5)
    df = pd.DataFrame(
        {"date": [CORTE - pd.Timedelta(days=d) for d in (0, 100, 200)], "internacional": [0, 0, 1]}
    ).astype({"internacional": bool})
    np.testing.assert_allclose(BT.pesos(df, CORTE, p), [1.0, 0.5, 0.25 * 5])


def test_equipo_desconocido_hereda_su_liga(modelo):
    lam_k = modelo.coef[modelo.indice["lin:K"]]
    assert modelo.fuerza("NUEVO", "K") == pytest.approx(lam_k)


def test_muestreo_conjunto_correlaciona_equipos_de_la_misma_liga(modelo):
    rng = np.random.default_rng(1)
    s = modelo.muestrear_fuerzas(["K1", "K2", "M1"], 4000, rng)
    assert s.shape == (4000, 3)
    np.testing.assert_allclose(
        s.mean(axis=0), [modelo.fuerza(e) for e in ["K1", "K2", "M1"]], atol=0.05
    )
    c = np.corrcoef(s.T)
    assert c[0, 1] > 0.2  # comparten λ_K
    assert c[0, 2] < c[0, 1]


def test_predecir_coincide_con_p_partida_en_internacional(modelo):
    fila = pd.DataFrame(
        {
            "blue": ["K2"],
            "red": ["M1"],
            "linaje_blue": ["K"],
            "linaje_red": ["M"],
            "internacional": [True],
        }
    )
    assert modelo.predecir(fila)[0] == pytest.approx(modelo.p_partida("K2", "M1", "azul"))
