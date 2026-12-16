import duckdb
import numpy as np
import pandas as pd
import pytest

from lolml.features.elo import ParamsElo
from lolml.models import backtest as B
from lolml.models import bt as BT


def _partidas():
    """Liga doméstica todo 2024 y un 'MSI 2025' en mayo con cruces K vs M."""
    rng = np.random.default_rng(3)
    filas = []
    dias = pd.date_range("2024-01-01", "2025-04-30", freq="D")
    for i, d in enumerate(dias):
        liga = "K" if i % 2 else "M"
        a, b = rng.choice([f"{liga}{j}" for j in range(1, 5)], 2, replace=False)
        filas.append(
            (f"d{i}", d, 1, "LCK", d.year, a, b, liga, liga, False, int(rng.random() < 0.5))
        )
    for j, d in enumerate(pd.date_range("2025-05-01", periods=10, freq="D")):
        a, b = (f"K{j % 4 + 1}", f"M{j % 4 + 1}") if j % 2 else (f"M{j % 4 + 1}", f"K{j % 4 + 1}")
        filas.append((f"i{j}", d, 1, "MSI", 2025, a, b, a[0], b[0], True, int(a[0] == "K")))
    cols = ["gameid", "date", "game", "league", "year", "blue", "red"]
    cols += ["linaje_blue", "linaje_red", "internacional", "blue_win"]
    return pd.DataFrame(filas, columns=cols)


P = _partidas()


def test_torneos_detecta_internacionales_con_inicio():
    lista = B.torneos(P, 2017, 2025)
    assert [t.nombre for t in lista] == ["MSI 2025"]
    assert lista[0].inicio == pd.Timestamp("2025-05-01")


def test_walk_forward_no_ve_el_propio_torneo():
    lista = B.torneos(P, 2017, 2025)
    pred = B.walk_forward_bt(P, lista, BT.ParamsBT(365, 1.0, 1.0))
    # Ningún cruce K-M antes del torneo: el modelo no puede saber que K es mejor
    assert len(pred) == 10
    assert np.allclose(pred["p_blue"].to_numpy(), pred["p_blue"].mean(), atol=0.15)
    assert (pred["emitida"] == pd.Timestamp("2025-05-01")).all()
    assert (pred["date"] >= pred["emitida"]).all()


def test_elo_congelado_ignora_el_torneo():
    lista = B.torneos(P, 2017, 2025)
    r1, _ = B.elo_congelado(P, lista[0].inicio, ParamsElo())
    alterado = P.copy()
    alterado.loc[alterado["league"] == "MSI", "blue_win"] = 0
    r2, _ = B.elo_congelado(alterado, lista[0].inicio, ParamsElo())
    assert r1 == r2


def test_metricas():
    m = B.metricas(np.array([0.5, 0.5]), np.array([1, 0]))
    assert m["log_loss"] == pytest.approx(np.log(2))
    assert m["brier"] == pytest.approx(0.25)


def test_guardar_predicciones_reemplaza_la_version(tmp_path):
    con = duckdb.connect(str(tmp_path / "x.duckdb"))
    lista = B.torneos(P, 2017, 2025)
    pred = B.walk_forward_50(P, lista)
    B.guardar_predicciones(con, pred, "v1")
    B.guardar_predicciones(con, pred, "v1")
    B.guardar_predicciones(con, pred, "v2")
    n = dict(con.execute("select version, count(*) from predictions group by 1").fetchall())
    assert n == {"v1": 10, "v2": 10}
    cols = {r[0] for r in con.execute("describe predictions").fetchall()}
    assert {"emitida", "creada", "p_blue", "modelo", "params"} <= cols
