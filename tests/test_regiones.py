import pandas as pd
import pytest

from lolml.features.elo import preparar_partidas
from lolml.ligas import cargar_ligas
from lolml.transform.regiones import asignar_linajes, linajes_por_temporada

LINAJES = pd.DataFrame(
    [
        ("A", 2024, "LCK", 50),
        ("A", 2025, "LCK", 50),
        ("B", 2025, "LPL", 50),
        ("C", 2023, "PCS", 30),
        ("C", 2026, "LCP", 30),
    ],
    columns=["equipo", "temporada", "linaje", "partidas_dom"],
)


def _p(filas):
    df = pd.DataFrame(filas, columns=["date", "blue", "red"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def test_internacional_por_linaje_no_por_torneo():
    out = asignar_linajes(_p([("2025-05-01", "A", "B"), ("2025-06-01", "A", "A2")]), LINAJES)
    assert out["internacional"].tolist() == [True, False]  # A2 sin linaje: no cuenta
    assert out["linaje_red"].tolist() == ["LPL", ""]


def test_hereda_la_temporada_mas_cercana_prefiriendo_la_anterior():
    out = asignar_linajes(_p([("2026-03-01", "A", "B"), ("2024-09-01", "C", "B")]), LINAJES)
    assert out.loc[0, "linaje_blue"] == "LCK"  # 2026 -> 2025
    assert out.loc[0, "linaje_red"] == "LPL"
    # C en 2024: 2023 (PCS) y 2026 (LCP) -> la más cercana es 2023
    assert out.loc[1, "linaje_blue"] == "PCS"


def test_mismo_linaje_es_domestico_aunque_cambie_el_nombre_de_liga():
    lin = pd.DataFrame(
        [("X", 2018, "LEC", 10), ("Y", 2018, "LEC", 10)],
        columns=["equipo", "temporada", "linaje", "partidas_dom"],
    )
    out = asignar_linajes(_p([("2018-09-01", "X", "Y")]), lin)
    assert not out["internacional"].iloc[0]


@pytest.mark.data
def test_wlds_2026_es_domestico_lpl(con_real):
    ligas = cargar_ligas()
    p, _ = preparar_partidas(con_real, ligas)
    p = asignar_linajes(p, linajes_por_temporada(con_real, ligas))
    w = p[(p["league"] == "WLDs") & (p["date"].dt.year == 2026)]
    assert len(w) == 12
    assert not w["internacional"].any()
    assert set(w["linaje_blue"]) == {"LPL"}
    # FST, MSI y el evento principal de la EWC 2026 tienen cruces entre linajes
    inter26 = p[(p["date"].dt.year == 2026) & p["internacional"]]
    assert {"FST", "MSI", "EWC"} <= set(inter26["league"])
