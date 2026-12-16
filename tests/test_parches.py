import json

import httpx
import numpy as np
import pandas as pd
import pytest

from lolml import paths
from lolml.crystalball import efecto_parche as E
from lolml.ingest.wiki_parches import WikiParches, parche_oe
from lolml.transform.parches import campeon_parche, direccion, tabla_pagina


@pytest.mark.parametrize(
    "titulo, oe",
    [
        ("V6.18", "6.18"),
        ("V13.1b", "13.01"),
        ("V14.18", "14.18"),
        ("V25.S1.1", "15.01"),
        ("V25.S1.3", "15.03"),
        ("V25.04", "15.04"),
        ("V25.20", "15.20"),
        ("V26.20", "16.20"),
        ("V14.18 (Teamfight Tactics)", None),
        ("V2.0 (Wild Rift)", None),
    ],
)
def test_numeracion_riot_a_oe(titulo, oe):
    assert parche_oe(titulo) == oe


@pytest.mark.parametrize(
    "linea, d",
    [
        ("** Cooldown reduced to 10 seconds from 12.", 1),
        ("** Base damage reduced to {{ap|10 to 70}} from {{ap|20 to 80}}.", -1),
        ("** Mana cost increased to {{ap|45 to 65}} from {{ap|40 to 60}}.", -1),
        ("** Mana cost reduced to 30 at all ranks from {{ap|46 to 30}}.", 1),
        ("** Damage reduction reduced to 25% from 30%.", -1),
        ("** Sleep duration increased to {{ap|2.5 to 3 3}} seconds from {{fd|2.5}}.", 1),
        ("** Cooldown reduction increased to 20% from 10%.", 1),
        ("** Missile speed changed to 1500 from 1600.", 0),
        ("** {{sbc|Bug Fix:}} Fixed a bug where the VFX misplaced.", None),
        ("** {{ai|Resonating Strike|Lee Sin}}", None),
        ("** Basic attack visual effects have been updated.", None),
    ],
)
def test_direccion(linea, d):
    assert direccion(linea) == d


PAGINA = """== League of Legends V26.20 ==
=== Champions ===
;{{ci|Swain}}
* Stats
** Base magic resistance increased to 34 from 31.
** Base armor reduced to 23 from 25.
* {{ai|Vision of Empire|Swain}}
** Cooldown reduced to {{ap|20 to 16}} seconds from {{ap|22 to 18}}.
;{{ci|Orianna}}
* {{ai|Command: Shockwave|Orianna}}
** {{sbc|Bug Fix:}} Fixed a bug where the VFX and hitbox become misplaced.
;{{ci|Tahm Kench}}
** Base health reduced to 540 from 610.
** Health growth increased to 102 from 95.
=== ARAM ===
;{{ci|Ashe}}
** Damage dealt increased to 105% from 100%.
"""


def test_tabla_pagina():
    t = tabla_pagina("V26.20", "V26.20", PAGINA).set_index("campeon")
    assert set(t.index) == {"Swain", "Tahm Kench"}  # Orianna solo bug; Ashe es ARAM
    assert t.loc["Swain", "tipo"] == "buff" and t.loc["Swain", "dudoso"]
    assert t.loc["Tahm Kench", "tipo"] == "ajuste"
    assert t.loc["Swain", "parche"] == "16.20"


def test_redirecciones_no_duplican():
    pags = [
        {"titulo": "V25.01", "destino": "V25.S1.1", "texto": PAGINA},
        {"titulo": "V25.S1.1", "destino": "V25.S1.1", "texto": PAGINA},
    ]
    t = campeon_parche(pags, {"15.01"})
    assert len(t) == 2 and t["es_worlds"].all() and (t["parche"] == "15.01").all()


def test_cache_no_pide_dos_veces(tmp_path):
    llamadas = []

    def manejar(req):
        llamadas.append(req)
        datos = {
            "query": {
                "pages": {
                    "1": {"title": "V26.20", "revisions": [{"slots": {"main": {"*": PAGINA}}}]}
                }
            }
        }
        return httpx.Response(200, content=json.dumps(datos).encode())

    w = WikiParches(
        "test",
        raiz=tmp_path,
        pausa=0,
        cliente=httpx.Client(transport=httpx.MockTransport(manejar)),
        log=tmp_path / "descargas.csv",
    )
    a = w.pagina("V26.20")
    b = w.pagina("V26.20")
    assert a == b and len(llamadas) == 1 and w.de_cache == 1
    assert (tmp_path / "V26.20.json").exists()


def test_regresion_recupera_efecto():
    rng = np.random.default_rng(0)
    N = 4000
    df = pd.DataFrame(
        {
            "x": rng.uniform(0.02, 0.6, N),
            "buff": rng.random(N) < 0.1,
            "nerf": rng.random(N) < 0.1,
            "ajuste": False,
            "rework": False,
            "worlds": False,
            "rol": "mid",
            "n": 200,
        }
    )
    for t in E.TIPOS:
        df[t] = df[t].astype(int)
    eta = np.log(df["x"] / (1 - df["x"])) + 0.5 * df["buff"] - 0.7 * df["nerf"]
    df["y"] = rng.binomial(200, 1 / (1 + np.exp(-eta)))
    df["x_ult"] = df["x"]
    a = E.ajustar(df, E.Spec(worlds=False, tendencia=False, l2=0.0))
    c = a.tabla()
    assert abs(c["buff"] - 0.5) < 0.1 and abs(c["nerf"] + 0.7) < 0.1
    assert abs(c["logit_x"] - 1) < 0.05


def test_26_20_con_datos_reales():
    ruta = paths.RAW / "wiki_parches" / "V26.20.json"
    if not ruta.exists():
        pytest.skip("sin la página V26.20 en raw: ejecuta `lolml parches`")
    p = WikiParches._leer(ruta.read_bytes(), "V26.20")
    t = tabla_pagina(p["titulo"], p["destino"], p["texto"]).set_index("campeon")["tipo"]
    buffs = [
        "Diana",
        "Kennen",
        "Kindred",
        "Lillia",
        "Lucian",
        "Mordekaiser",
        "Neeko",
        "Smolder",
        "Tahm Kench",
        "Vayne",
        "Swain",
    ]
    for c in buffs:
        assert t[c] == "buff", c
    for c in ["Ashe", "Ambessa", "Yunara"]:
        assert t[c] == "nerf", c
