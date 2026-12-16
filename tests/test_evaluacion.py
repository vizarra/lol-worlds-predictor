import numpy as np
import pandas as pd
import pytest

from lolml.models import backtest as B
from lolml.models import evaluacion as V

COLS = ["gameid", "date", "game", "league", "year", "blue", "red"]
COLS += ["linaje_blue", "linaje_red", "internacional", "blue_win"]


def _partida(gid, fecha, liga, blue, red, blue_win):
    d = pd.Timestamp(fecha)
    return (gid, d, 1, liga, d.year, blue, red, blue[0], red[0], blue[0] != red[0], blue_win)


def _partidas():
    """MSI 2024: K gana 4 de 5 a M. MSI 2025 (el torneo a evaluar): M gana siempre."""
    filas = []
    for j in range(5):
        filas.append(_partida(f"a{j}", f"2024-05-0{j + 1}", "MSI", "K1", "M1", int(j < 4)))
    for j in range(4):
        blue, red = ("K2", "M2") if j % 2 else ("M2", "K2")
        filas.append(_partida(f"b{j}", f"2025-05-0{j + 1}", "MSI", blue, red, int(blue[0] == "M")))
    return pd.DataFrame(filas, columns=COLS)


P = _partidas()


def test_ranking_y_acierto_de_la_regla():
    previas = P[P["year"] == 2024]
    rk = V.ranking_linajes(previas)
    assert rk["K"] == pytest.approx(5 / 7) and rk["M"] == pytest.approx(2 / 7)
    assert V.acierto_regla(previas, rk) == pytest.approx(0.8)


def test_region_no_ve_el_propio_torneo():
    t = next(t for t in B.torneos(P, 2017, 2025) if t.year == 2025)
    pred = V.walk_forward_region(P, [t])
    p_k = np.where(pred["blue"].str[0] == "K", pred["p_blue"], 1 - pred["p_blue"])
    # Solo sabe que K ganó en 2024: sigue apostando por K aunque en 2025 pierda siempre
    assert np.allclose(p_k, 0.8)
    alterado = P.copy()
    alterado.loc[alterado["year"] == 2025, "blue_win"] = 0
    assert np.allclose(V.walk_forward_region(alterado, [t])["p_blue"], pred["p_blue"])


def test_region_sin_historial_da_moneda():
    t = next(t for t in B.torneos(P, 2017, 2025) if t.year == 2024)
    assert np.allclose(V.walk_forward_region(P, [t])["p_blue"], 0.5)


def _pred(filas):
    cols = ["modelo", "torneo", "gameid", "date", "blue", "red", "internacional", "p_blue"]
    return pd.DataFrame(filas, columns=[*cols, "blue_win"])


def test_series_agrupa_por_dia_y_par_cambiando_de_lado():
    d = "2025-10-20"
    pred = _pred(
        [
            ("bt", "WLDs 2025", "g1", f"{d} 10:00", "A", "B", True, 0.7, 1),
            ("bt", "WLDs 2025", "g2", f"{d} 11:00", "B", "A", True, 0.4, 1),  # gana B
            ("bt", "WLDs 2025", "g3", f"{d} 12:00", "A", "B", True, 0.6, 1),
            ("bt", "WLDs 2025", "g4", "2025-10-21 10:00", "C", "A", True, 0.55, 0),
            ("bt", "WLDs 2025", "g5", "2025-10-22 10:00", "C", "D", False, 0.9, 1),
        ]
    )
    s = V.series(pred)
    assert len(s) == 2  # la partida no internacional no cuenta
    ab = s[(s["a"] == "A") & (s["b"] == "B")].iloc[0]
    assert ab["partidas"] == 3 and ab["victorias_a"] == 2 and ab["acierto"] == 1
    assert ab["p_a"] == pytest.approx((0.7 + 0.6 + 0.6) / 3)


def test_series_descarta_empates():
    pred = _pred(
        [
            ("bt", "T", "g1", "2025-01-01 10:00", "A", "B", True, 0.7, 1),
            ("bt", "T", "g2", "2025-01-01 11:00", "A", "B", True, 0.7, 0),
        ]
    )
    assert V.series(pred).empty


def test_calibracion_por_tramos_del_favorito():
    pred = _pred(
        [
            ("bt", "T", "g1", "2025-01-01", "A", "B", True, 0.55, 1),
            ("bt", "T", "g2", "2025-01-01", "A", "B", True, 0.45, 1),  # favorito B, pierde
            ("bt", "T", "g3", "2025-01-01", "A", "B", True, 0.95, 1),
            ("bt", "T", "g4", "2025-01-01", "A", "B", True, 0.05, 0),
        ]
    )
    c = V.calibracion(pred, tramos=5)
    assert list(c["n"]) == [2, 2]
    assert c.iloc[0]["frecuencia"] == 0.5 and c.iloc[1]["frecuencia"] == 1.0
    assert c.iloc[1]["p_media"] == pytest.approx(0.95)


def test_congelado_no_ve_partidas_posteriores_al_corte():
    from lolml.features.elo import ParamsElo
    from lolml.models import bt as BT

    t = B.Torneo("MSI 2025", "MSI", 2025, pd.Timestamp("2025-05-01"))
    test = P[P["year"] == 2025]
    a = V.predecir_congelado(P, test, t, BT.ParamsBT(365, 1.0, 1.0), ParamsElo())
    alterado = P.copy()
    alterado.loc[alterado["year"] == 2025, "blue_win"] = 1 - alterado["blue_win"]
    b = V.predecir_congelado(
        alterado, alterado[alterado["year"] == 2025], t, BT.ParamsBT(365, 1.0, 1.0), ParamsElo()
    )
    assert set(a["modelo"]) == {"bt", "region", "elo", "50%"}
    assert np.allclose(a["p_blue"], b["p_blue"])
