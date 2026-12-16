import tomllib

import numpy as np
import pytest

from lolml import paths
from lolml.crystalball import motor as M
from lolml.crystalball import preguntas as Q
from lolml.crystalball import resumen as R

RNG = np.random.default_rng


# ----------------------------------------------------------------------------- ranking


def test_ranking_puntos_esperados():
    # A siempre 1.º, B 2.º, C 3.º, D nunca puntúa
    v = np.tile([10.0, 5.0, 3.0, 1.0], (100, 1))
    r = Q.ranking(0, "x", v, list("ABCD"), RNG(0))
    assert r.opciones[:3] == [("A", 50.0), ("B", 20.0), ("C", 10.0)]
    assert r.valor("D") == 0.0


def test_ranking_menor_es_mejor_y_elegibles():
    v = np.tile([10.0, 5.0, 3.0, 1.0], (100, 1))
    r = Q.ranking(0, "x", v, list("ABCD"), RNG(0), mayor=False)
    assert r.eleccion == "D"
    eleg = np.tile([True, True, False, False], (100, 1))
    r = Q.ranking(0, "x", v, list("ABCD"), RNG(0), elegible=eleg)
    assert [e for e, _ in r.opciones[:2]] == ["A", "B"]
    assert r.valor("C") == 0.0  # no elegible: no puntúa aunque quede 3.º


def test_ranking_empates_se_reparten():
    v = np.ones((20_000, 2))
    r = Q.ranking(0, "x", v, ["A", "B"], RNG(1))
    assert r.valor("A") == pytest.approx(35.0, abs=0.6)  # 50·½ + 20·½


def test_ranking_nan_no_puntua():
    v = np.array([[np.nan, 1.0]])
    r = Q.ranking(0, "x", v, ["A", "B"], RNG(0))
    assert r.eleccion == "B" and r.valor("A") == 0.0


def test_opcion_y_tramos():
    x = np.array([2, 3, 3, 4, 5, 6])
    t = Q._tramo(x, [("2", 0, 2), ("3", 3, 3), ("4", 4, 4), ("5+", 5, np.inf)])
    assert t == pytest.approx({"2": 1 / 6, "3": 2 / 6, "4": 1 / 6, "5+": 2 / 6})
    r = Q.opcion(1, "x", t)
    assert r.eleccion in ("3", "5+") and r.tipo == "opcion"


def test_puntuar():
    m = [
        Q.Respuesta(1, "a", "opcion", [("Sí", 0.7), ("No", 0.3)]),
        Q.Respuesta(2, "b", "ranking", [("X", 20.0), ("Y", 10.0)]),
    ]
    real = [
        Q.Respuesta(1, "a", "opcion", [("Sí", 1.0), ("No", 0.0)]),
        Q.Respuesta(2, "b", "ranking", [("Y", 50.0), ("X", 20.0)]),
    ]
    f = Q.puntuar(m, real)
    assert f[0]["acierto"] and not f[1]["acierto"] and f[1]["puntos"] == 20.0


# ----------------------------------------------------------------------------- etapas


def _series_un_torneo():
    # 0 campeón (3-0), 1 finalista (3-1), 2 y 3 semis, 4..7 cuartos; 8 eliminado 1-3
    jugadas = [("suizo", t, 8, 1, t) for t in range(8)]  # 8 suma 8 derrotas (da igual)
    jugadas += [("suizo", 9, 1, 1, 9)]  # 1 pierde una
    jugadas += [
        ("cuartos", 0, 4, 5, 0),
        ("cuartos", 1, 5, 5, 1),
        ("cuartos", 2, 6, 5, 2),
        ("cuartos", 3, 7, 5, 3),
        ("semis", 0, 2, 5, 0),
        ("semis", 1, 3, 5, 1),
        ("final", 0, 1, 5, 0),
    ]
    return jugadas


def test_etapas_y_desempate_por_record():
    s = M.aplanar([_series_un_torneo()], np.zeros((1, 10)), 0.0)
    etapa, ko = R.etapas(s, 1, 10)
    assert ko[0, :8].all() and not ko[0, 8:].any()
    assert etapa[0, 0] == 63  # campeón con 0 derrotas suizas
    assert etapa[0, 1] == 52  # finalista con 1 derrota
    assert etapa[0, 2] == etapa[0, 3] == 43
    assert etapa[0, 4] == 33
    assert etapa[0, 9] == 1  # una victoria suiza, fuera de eliminatorias


def test_p_mvp():
    previa = np.array([1.0, 2, 1, 1, 1])
    factor = np.ones((3, 5))
    factor[1, 3] = 3.0  # el ADC del equipo 1 pesa el triple
    p = R.p_mvp(np.array([1, -1]), factor, previa)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert p[0].argmax() == 3
    np.testing.assert_allclose(p[1], previa / previa.sum())


# ----------------------------------------------------------------------------- datos reales


def test_resumen_real_worlds_2025(con_real):
    cfg = tomllib.loads((paths.CONFIG / "validacion" / "crystalball_2025.toml").read_text("utf-8"))
    val = cfg["validacion"]
    lin = {
        "T1": "LCK",
        "KT Rolster": "LCK",
        "Gen.G": "LCK",
        "Hanwha Life Esports": "LCK",
        "Anyone's Legend": "LPL",
        "Top Esports": "LPL",
        "CTBC Flying Oyster": "LCP",
        "G2 Esports": "LEC",
    }
    r = R.resumir_real(con_real, val["liga"], val["fases"], val["hasta"], lin, val["rol_mvp"])
    assert r.n_partidas[0] == 84
    assert r.distintos[0] == 95
    assert r.ko[0].sum() == 8
    ix = {e: i for i, e in enumerate(r.equipos)}
    assert r.etapa[0, ix["T1"]] > r.etapa[0, ix["KT Rolster"]] >= 50  # final T1–KT
    assert r.etapa[0, ix["T1"]] > r.etapa[0, ix["Hanwha Life Esports"]]
    resp = Q.responder(r, cfg, RNG(0))
    por_id = {x.id: x for x in resp}
    assert por_id[1].eleccion == "4" and por_id[13].eleccion == "ADC"
    assert por_id[17].eleccion == "Falso. Nunca."


def test_config_2026_tramos_y_mvp():
    cfg = tomllib.loads((paths.CONFIG / "crystalball_2026.toml").read_text("utf-8"))
    tramos = cfg["preguntas"]["p18"]["tramos"]
    assert tramos[-1]["etiqueta"] == "Más de 120" and tramos[-1]["desde"] == 120
    assert all(
        v["rol"] in ("top", "jng", "mid", "bot", "sup")
        for k, v in cfg["mvp_finales"].items()
        if k.isdigit()
    )


def _real_2025(con_real):
    cfg = tomllib.loads((paths.CONFIG / "validacion" / "crystalball_2025.toml").read_text("utf-8"))
    val = cfg["validacion"]
    r = R.resumir_real(con_real, val["liga"], val["fases"], val["hasta"], {}, val["rol_mvp"])
    return r, cfg


def test_p4_es_cara_a_cara(con_real):
    r, cfg = _real_2025(con_real)
    por_id = {x.id: x for x in Q.responder(r, cfg, RNG(0))}
    p4 = por_id[4]
    assert p4.tipo == "opcion"
    assert {e for e, _ in p4.opciones} == set(cfg["preguntas"]["p4"]["cara_a_cara"])
    assert sorted(v for _, v in p4.opciones) == [0.0, 1.0]  # en el torneo real: uno gana


def test_p9_p10_con_tasas_de_internacionales(con_real):
    r, cfg = _real_2025(con_real)
    sin = {x.id: x for x in Q.responder(r, cfg, RNG(0))}
    assert sin[9].eleccion == "No"  # máximo real de Worlds 2025: 14 kills
    con = {x.id: x for x in Q.responder(r, cfg, RNG(0), tasas={"p9": (0, 300), "p10": (300, 300)})}
    assert con[9].valor("Sí") == pytest.approx(float(Q.p_alguna(0, 300, r.n_partidas).mean()))
    assert con[9].eleccion == "No" and con[10].eleccion == "Sí"
    assert con[9].detalle["partidas de referencia"] == 300


def test_p18_con_incertidumbre_de_calibracion(con_real):
    r, cfg = _real_2025(con_real)
    sin = {x.id: x for x in Q.responder(r, cfg, RNG(0))}
    assert sin[18].valor("0-99") == 1.0  # 95 reales
    con = {x.id: x for x in Q.responder(r, cfg, RNG(0), sigma_distintos=4.0)}
    assert "σ de calibración añadida" in con[18].detalle
    assert con[18].detalle["sin ella"] == "0-99"


def test_p9_zona_dudosa_responde_no(con_real):
    r, cfg = _real_2025(con_real)
    cfg["preguntas"]["p9"] = {
        "umbral": 15,
        "modelo": "max_kills",
        "zona_dudosa": [0.45, 0.55],
        "si_dudosa": "No",
    }
    r.p_kills_umbral = np.full(r.n, 0.52)
    p9 = {x.id: x for x in Q.responder(r, cfg, RNG(0))}[9]
    assert p9.eleccion == "No" and "zona dudosa" in p9.detalle
    r.p_kills_umbral = np.full(r.n, 0.60)
    assert {x.id: x for x in Q.responder(r, cfg, RNG(0))}[9].eleccion == "Sí"


# ----------------------------------------------------------------------------- distribuciones


def test_distribuciones_para_el_informe():
    from types import SimpleNamespace

    n = 4
    r = SimpleNamespace(
        n=n,
        jugadores=["Peyz", "Gumayusi", "Otro"],
        kills=np.array([[50.0, 40, 1], [60, 70, 2], [55, 55, 3], [10, 20, 4]]),
        n_partidas=np.array([100, 101, 102, 103]),
        antes_32=np.array([40.0, 50, 60, 70]),
    )
    cfg = {"preguntas": {"p4": {"cara_a_cara": ["Peyz", "Gumayusi"]}, "p5": {"jugador": "Faker"}}}
    p18 = Q.Respuesta(
        18, "x", "opcion", [("100-104", 1.0)], muestras=np.array([100, 101, 102, 104.0])
    )
    df = Q.distribuciones(r, cfg, [p18])
    assert len(df) == n
    assert list(df.columns) == [
        "sim",
        "n_partidas",
        "antes_32",
        "distintos",
        "kills_Peyz",
        "kills_Gumayusi",
    ]  # Faker no juega: sin columna
    assert df["kills_Gumayusi"].tolist() == [40, 70, 55, 20]
    assert df["distintos"].tolist() == [100, 101, 102, 104]


def test_p18_muestras_son_las_de_la_respuesta(con_real):
    r, cfg = _real_2025(con_real)
    resp = Q.responder(r, cfg, RNG(0), sigma_distintos=4.0)
    p18 = {x.id: x for x in resp}[18]
    df = Q.distribuciones(r, cfg, resp)
    tramos = [(t["etiqueta"], t["desde"], t["hasta"]) for t in cfg["preguntas"]["p18"]["tramos"]]
    assert Q._tramo(df["distintos"].to_numpy(), tramos) == dict(p18.opciones)
