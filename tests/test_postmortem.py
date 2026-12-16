import numpy as np
import pandas as pd
import pytest

from lolml import postmortem as PM


def _p(fecha, blue, red, blue_win):
    return {"date": pd.Timestamp(fecha), "blue": blue, "red": red, "blue_win": blue_win}


def test_agrupar_series_por_par_y_hueco():
    d = pd.DataFrame(
        [
            _p("2026-10-14 10:00", "A", "B", 1),
            _p("2026-10-14 11:00", "B", "A", 1),
            _p("2026-10-14 12:00", "A", "B", 0),  # B gana 2-1
            _p("2026-10-14 13:00", "C", "D", 1),
            _p("2026-10-20 10:00", "A", "B", 1),  # otra serie: más de 8 h después
        ]
    )
    s = PM.agrupar_series(d)
    assert len(s) == 3
    assert s.iloc[0][["victorias_a", "victorias_b", "ganador", "perdedor"]].tolist() == [
        1,
        2,
        "B",
        "A",
    ]
    assert s.iloc[2]["ganador"] == "A"


def _series(filas):
    return pd.DataFrame(filas, columns=["inicio", "a", "b", "ganador", "perdedor"]).assign(
        inicio=lambda x: pd.to_datetime(x["inicio"])
    )


FASES = {"playin": "2026-10-13", "suizo": "2026-10-16", "eliminatorias": "2026-10-29"}


def test_asignar_fases_y_rondas_de_eliminatorias():
    filas = [("2026-10-01", "X", "Y", "X", "Y")]  # antes del torneo: fuera
    filas += [("2026-10-13", "A", "B", "A", "B"), ("2026-10-17", "A", "C", "C", "A")]
    filas += [(f"2026-10-{29 + i}", f"Q{i}", f"R{i}", f"Q{i}", f"R{i}") for i in range(3)]
    filas += [("2026-11-01", "Q0", "Q1", "Q0", "Q1")]
    s = PM.asignar_fases(_series(filas), FASES)
    assert s["fase"].tolist() == ["playin", "suizo", "cuartos", "cuartos", "cuartos", "cuartos"]


def test_playin_ganador_favorito_y_r1():
    reales = _series(
        [
            ("2026-10-13", "C9", "KC", "KC", "C9"),
            ("2026-10-13", "FUR", "MVK", "MVK", "FUR"),
            ("2026-10-15", "KC", "MVK", "KC", "MVK"),
        ]
    )
    campeon = pd.DataFrame({"blue": ["KC", "C9", "MVK", "FUR"], "p_blue": [0.6, 0.3, 0.07, 0.03]})
    serie = pd.DataFrame(
        {
            "gameid": ["R1: C9 vs KC", "R1: FUR vs MVK", "Final superior: X"],
            "blue": ["C9", "FUR", "MVK"],
            "red": ["KC", "MVK", "KC"],
            "p_blue": [0.37, 0.46, 0.2],
        }
    )
    r = PM.puntuar_playin(campeon, serie, reales)
    assert r["ganador"] == "KC" and r["acierto"] and r["p_ganador_real"] == 0.6
    assert [x["gana"] for x in r["r1"]] == [0, 0]


def test_suizo_balance_y_metricas():
    reales = _series(
        [
            ("2026-10-16", "A", "B", "A", "B"),
            ("2026-10-17", "A", "C", "A", "C"),
            ("2026-10-18", "A", "D", "A", "D"),  # A 3-0
            ("2026-10-18", "B", "C", "C", "B"),
        ]
    )
    assert PM.balance_suizo(reales)["A"] == "3-0" and PM.balance_suizo(reales)["B"] == "0-2"
    pred = pd.DataFrame(
        {
            "gameid": ["A: 3-0", "A: 3-1", "A: avanza", "B: 0-3", "B: avanza"],
            "blue": ["A", "A", "A", "B", "B"],
            "p_blue": [0.4, 0.3, 0.9, 0.2, 0.3],
        }
    )
    r = PM.puntuar_suizo(pred, reales)
    assert r["equipos"] == 2
    assert r["brier_avanza"] == pytest.approx(((0.9 - 1) ** 2 + 0.3**2) / 2)
    assert r["acierto_avanza"] == 1.0


def test_cuadro_rondas_y_campeon():
    ko = _series(
        [("2026-10-29", f"T{i}", f"U{i}", f"T{i}", f"U{i}") for i in range(4)]
        + [("2026-11-01", "T0", "T1", "T1", "T0"), ("2026-11-01", "T2", "T3", "T2", "T3")]
        + [("2026-11-08", "T1", "T2", "T2", "T1")]
    )
    ko = PM.asignar_fases(ko, {"eliminatorias": "2026-10-29"})
    llegan = PM.rondas_alcanzadas(ko)
    assert llegan["final"] == {"T1", "T2"} and llegan["campeon"] == {"T2"}
    pred = pd.DataFrame(
        {
            "gameid": ["T1: campeon", "T2: campeon", "T1: final", "T2: final"],
            "blue": ["T1", "T2", "T1", "T2"],
            "p_blue": [0.5, 0.2, 0.7, 0.4],
        }
    )
    r = PM.puntuar_cuadro(pred, ko)
    assert r["campeon"] == "T2" and r["p_campeon_real"] == 0.2 and r["puesto_del_campeon"] == 2
    assert r["por_ronda"]["final"]["brier"] == pytest.approx((0.3**2 + 0.6**2) / 2)


def test_metricas_basicas():
    assert PM.log_loss([0.5, 0.5], [1, 0]) == pytest.approx(np.log(2))
    assert PM.brier([1.0, 0.0], [1, 0]) == 0.0


def test_generar_md_con_secciones_parciales():
    s = {
        "torneo": "Worlds 2026",
        "emision": "2026-10-11",
        "datos_hasta": "2026-11-10",
        "por_partida": [
            {
                "modelo": "bt",
                "n": 80,
                "log_loss": 0.6,
                "brier": 0.2,
                "precision": 0.66,
                "series": 40,
                "precision_series": 0.7,
            },
            {
                "modelo": "50%",
                "n": 80,
                "log_loss": 0.693,
                "brier": 0.25,
                "precision": 0.5,
                "series": 40,
                "precision_series": 0.5,
            },
        ],
        "playin": {},
        "suizo": {},
        "cuadro": {
            "campeon": "T1",
            "puesto_del_campeon": 2,
            "p_campeon_real": 0.2,
            "favorito": "Gen.G",
            "p_favorito": 0.3,
            "por_ronda": {},
        },
        "crystalball": [
            {
                "id": 1,
                "pregunta": "P",
                "eleccion": "4",
                "real": "4",
                "acierto": True,
                "puntos": None,
            },
            {
                "id": 13,
                "pregunta": "MVP",
                "eleccion": "Jungla",
                "real": "sin dato",
                "acierto": None,
                "puntos": None,
            },
        ],
    }
    md = PM.generar_md(s)
    assert "| Bradley–Terry | 80 | 0,600 |" in md and "66,0 %" in md
    assert "**1 de 1** respuestas acertadas (1 sin dato)." in md
    assert "## Play-In" not in md and "puesto 2" in md


def test_sin_predicciones_guardadas_se_omite_la_fase():
    reales = _series([("2026-10-13", "A", "B", "A", "B")])
    vacio = pd.DataFrame(columns=["gameid", "blue", "red", "p_blue"])
    assert PM.puntuar_playin(vacio, vacio, reales) == {}
    assert PM.puntuar_suizo(vacio, reales) == {}
    assert PM.puntuar_cuadro(vacio, reales.assign(fase="final")) == {}
