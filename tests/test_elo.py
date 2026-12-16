import math

import pandas as pd
import pytest

from lolml.features.elo import (
    ParamsElo,
    actualizar,
    calcular_elo,
    cargar_params,
    esperado,
    guardar_config,
    log_loss,
    p_serie,
    preparar_partidas,
    ventaja_azul_expansiva,
    winrate_a_puntos,
    winrate_azul,
)
from lolml.ligas import cargar_ligas

PARAMS = ParamsElo(k=24, alpha=0.25, media=1500, ventaja_azul_inicial=10)


def _partidas(filas):
    """filas: (fecha, game, azul, rojo, gana_azul)."""
    df = pd.DataFrame(filas, columns=["date", "game", "blue", "red", "blue_win"])
    df["date"] = pd.to_datetime(df["date"])
    df["gameid"] = [f"g{i:03d}" for i in range(len(df))]
    df["league"] = "LCK"
    return df


BASE = _partidas(
    [
        ("2023-03-01 10:00", 1, "A", "B", 1),
        ("2023-03-01 10:00", 2, "B", "A", 0),  # misma hora: ordena por nº de partida
        ("2023-06-01 10:00", 1, "A", "C", 0),
        ("2024-02-01 10:00", 1, "C", "B", 1),
        ("2024-05-01 10:00", 1, "B", "A", 1),
        ("2025-01-10 10:00", 1, "A", "C", 1),
    ]
)


# --- p_serie -----------------------------------------------------------------


@pytest.mark.parametrize("bo", [1, 3, 5])
def test_p_serie_mitad(bo):
    assert p_serie(0.5, bo) == pytest.approx(0.5, abs=1e-15)


def test_p_serie_valores_y_simetria():
    assert p_serie(0.6, 3) == pytest.approx(0.648)
    assert p_serie(0.6, 5) == pytest.approx(0.68256)
    for bo in (1, 3, 5):
        for p in (0.0, 0.2, 0.37, 0.9, 1.0):
            assert p_serie(p, bo) + p_serie(1 - p, bo) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        p_serie(0.5, 2)


# --- simetría ------------------------------------------------------------------


@pytest.mark.parametrize("ra,rb,v", [(1500, 1500, 0), (1620, 1480, 25), (1400, 1700, -30)])
def test_elo_simetrico(ra, rb, v):
    assert esperado(ra, rb, v) + esperado(rb, ra, -v) == pytest.approx(1.0)
    for gana in (True, False):
        na, nb = actualizar(ra, rb, gana, 24, v)
        assert na + nb == pytest.approx(ra + rb)  # suma constante
        mb, ma = actualizar(rb, ra, not gana, 24, -v)  # intercambiar A y B
        assert (ma, mb) == pytest.approx((na, nb))


def test_calcular_elo_conserva_la_suma_dentro_de_temporada():
    res = calcular_elo(BASE[BASE["date"] < "2024-01-01"], PARAMS)
    assert res["elo_blue_pre"].iloc[0] == res["elo_red_pre"].iloc[0] == 1500
    assert res["p_blue"].iloc[0] == pytest.approx(esperado(1500, 1500, 10))  # 1ª temporada


# --- orden y regresión ---------------------------------------------------------


def test_orden_por_fecha_y_numero_de_partida():
    desordenado = BASE.iloc[::-1].copy()
    desordenado["gameid"] = desordenado["gameid"].str.replace("g", "z")  # gameid sin orden
    res = calcular_elo(desordenado, PARAMS)
    assert list(res["game"].iloc[:2]) == [1, 2]
    assert list(res["blue"].iloc[:2]) == ["A", "B"]


def test_regresion_a_la_media_el_1_de_enero():
    res = calcular_elo(BASE, PARAMS)
    fin_2023 = calcular_elo(BASE[BASE["date"] < "2024-01-01"], PARAMS)
    # rating de C tras su partida de junio de 2023
    c = fin_2023.iloc[-1]
    c_post = actualizar(c["elo_blue_pre"], c["elo_red_pre"], False, 24, c["ventaja_azul"])[1]
    primera_2024 = res[res["date"] >= "2024-01-01"].iloc[0]
    assert primera_2024["blue"] == "C"
    assert primera_2024["elo_blue_pre"] == pytest.approx(1500 + 0.75 * (c_post - 1500))


# --- sin fuga de información ---------------------------------------------------


def test_elo_pre_no_usa_partidas_posteriores():
    corte = pd.Timestamp("2024-03-01")
    original = calcular_elo(BASE, PARAMS)
    alterado = BASE.copy()
    fut = alterado["date"] > corte
    alterado.loc[fut, "blue_win"] = 1 - alterado.loc[fut, "blue_win"]  # invierte el futuro
    alterado = pd.concat(
        [alterado, _partidas([("2026-01-01 10:00", 1, "A", "B", 1)]).assign(gameid="extra")]
    )
    otro = calcular_elo(alterado, PARAMS)
    cols = ["gameid", "elo_blue_pre", "elo_red_pre", "ventaja_azul", "p_blue"]
    a = original.loc[original["date"] <= corte, cols].reset_index(drop=True)
    b = otro.loc[otro["date"] <= corte, cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_elo_pre_no_usa_el_resultado_de_su_propia_partida():
    a = calcular_elo(BASE, PARAMS)
    invertida = BASE.copy()
    invertida.loc[3, "blue_win"] = 1 - invertida.loc[3, "blue_win"]
    b = calcular_elo(invertida, PARAMS)
    assert a.loc[3, "elo_blue_pre"] == b.loc[3, "elo_blue_pre"]
    assert a.loc[3, "p_blue"] == b.loc[3, "p_blue"]


def test_ventaja_azul_solo_con_temporadas_anteriores():
    df = BASE.assign(temporada=BASE["date"].dt.year)
    v = ventaja_azul_expansiva(df, inicial=7.0)
    assert v[2023] == 7.0
    # 2024 usa solo 2023 (el azul gana 1 de 3)
    assert v[2024] == pytest.approx(400 * math.log10(1 / 2))
    cambiado = df.copy()
    cambiado.loc[cambiado["temporada"] == 2025, "blue_win"] = 0
    assert ventaja_azul_expansiva(cambiado, 7.0)[2024] == v[2024]


# --- métricas y config ---------------------------------------------------------


def test_winrate_extremo_no_diverge():
    assert math.isfinite(winrate_a_puntos(1.0)) and math.isfinite(winrate_a_puntos(0.0))
    assert winrate_a_puntos(0.5) == 0.0


def test_log_loss():
    assert log_loss([0.5, 0.5], [1, 0]) == pytest.approx(0.693147, rel=1e-5)
    assert log_loss([1.0], [1]) == pytest.approx(0.0, abs=1e-9)


def test_config_ida_y_vuelta(tmp_path):
    res = calcular_elo(BASE, PARAMS)
    ventajas = dict(zip(res["temporada"], res["ventaja_azul"], strict=True))
    path = tmp_path / "elo.toml"
    guardar_config(PARAMS, winrate_azul(res), ventajas, path)
    assert cargar_params(path) == PARAMS
    assert "[ventaja_azul.por_temporada]" in path.read_text(encoding="utf-8")


# --- datos reales ----------------------------------------------------------------


@pytest.mark.data
def test_lista_fija_existe_en_los_datos(con_real):
    codigos = {r[0] for r in con_real.execute("select distinct league from oe").fetchall()}
    faltan = [
        lg.codigo
        for lg in cargar_ligas()
        if lg.fuente == "oracles_elixir" and lg.codigo not in codigos
    ]
    assert not faltan, f"Códigos de la lista fija que no aparecen en OE: {faltan}"


@pytest.mark.data
def test_partidas_reales_bien_formadas(con_real):
    buenas, malas = preparar_partidas(con_real, cargar_ligas())
    assert buenas["gameid"].is_unique
    assert (buenas["blue"] != buenas["red"]).all()
    assert set(buenas["blue_win"].unique()) <= {0, 1}
    assert len(malas) < 0.001 * len(buenas)
