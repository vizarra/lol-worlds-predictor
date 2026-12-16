from lolml.picks import casi_empate, generar_md


def _r(id_, tipo, ops, pregunta="x"):
    return {"id": id_, "tipo": tipo, "pregunta": pregunta, "eleccion": ops[0][0], "opciones": ops}


def test_casi_empate():
    assert casi_empate(_r(1, "opcion", [("Sí", 0.52), ("No", 0.48)]))
    assert not casi_empate(_r(1, "opcion", [("Sí", 0.70), ("No", 0.30)]))
    assert casi_empate(_r(2, "ranking", [("A", 10.0), ("B", 9.0)]))
    assert not casi_empate(_r(2, "ranking", [("A", 30.0), ("B", 16.0)]))


def test_generar_md():
    md = generar_md(
        [("Karmine Corp", 0.58), ("Cloud9", 0.30)],
        [
            _r(17, "opcion", [("Falso. Nunca.", 0.99), ("Verdadero, creo...", 0.01)], "¿Teemo?"),
            _r(12, "ranking", [("Gen.G", 9.6), ("Karmine Corp", 9.0)], "Partida más corta"),
        ],
        {"generado": "2026-10-14", "datos_hasta": "2026-10-13", "n": 20000, "seed": 7},
    )
    assert "**Pick: Karmine Corp** (58.0%" in md
    assert "**Falso. Nunca.**" in md and "**Gen.G** ⚠️" in md
    assert md.index("| 12 |") < md.index("| 17 |")
    assert "Casi empates: P12." in md


def test_respuesta_fijada_con_nota():
    r = _r(9, "opcion", [("No", 0.36), ("Sí", 0.64)], "¿≥15 kills?")
    r["detalle"] = {"nota": "Casi una moneda al aire."}
    md = generar_md([("KC", 0.6)], [r], {"generado": "x", "datos_hasta": "y", "n": 1, "seed": 7})
    assert "**No** ⚠️ | fijada (ver nota)" in md
    assert "- **P9**: Casi una moneda al aire." in md and "Casi empates: P9." in md
