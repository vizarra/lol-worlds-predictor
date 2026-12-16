"""`lolml download --archivo`: CSV de Oracle's Elixir bajado a mano."""

import csv

import pytest

from lolml.ingest import oracles_elixir as OE

NOMBRE = "2026_LoL_esports_match_data_from_OraclesElixir.csv"


def _dirs(tmp_path):
    return {
        "raw_dir": tmp_path / "raw",
        "historial": tmp_path / "raw" / "_historial",
        "tmp_dir": tmp_path / ".tmp",
        "log": tmp_path / "descargas.csv",
    }


def _csv(carpeta, texto, nombre=NOMBRE):
    carpeta.mkdir(parents=True, exist_ok=True)
    p = carpeta / nombre
    p.write_text(texto, encoding="utf-8")
    return p


def test_importar_nuevo_copia_sin_tocar_el_origen(tmp_path):
    d = _dirs(tmp_path)
    origen = _csv(tmp_path / "descargas_navegador", "gameid,result\n1,1\n2,0\n")
    r = OE.importar(origen, **d)
    assert r.accion == "nuevo" and r.filas == 2 and r.url == f"manual:{NOMBRE}"
    assert origen.exists() and (d["raw_dir"] / NOMBRE).read_text(encoding="utf-8") == (
        origen.read_text(encoding="utf-8")
    )
    filas = list(csv.DictReader(d["log"].open(encoding="utf-8")))
    assert [f["accion"] for f in filas] == ["nuevo"]


def test_importar_version_nueva_archiva_la_anterior(tmp_path):
    d = _dirs(tmp_path)
    OE.importar(_csv(tmp_path / "v1", "gameid,result\n1,1\n"), **d)
    r = OE.importar(_csv(tmp_path / "v2", "gameid,result\n1,1\n2,0\n"), **d)
    assert r.accion == "actualizado"
    assert len(list(d["historial"].iterdir())) == 1
    assert OE.importar(_csv(tmp_path / "v3", "gameid,result\n1,1\n2,0\n"), **d).accion == (
        "sin_cambios"
    )


@pytest.mark.parametrize(
    "nombre", ["datos.csv", "2015_LoL_esports_match_data_from_OraclesElixir.csv"]
)
def test_importar_rechaza_nombres_inesperados(tmp_path, nombre):
    origen = _csv(tmp_path / "x", "gameid\n1\n", nombre)
    with pytest.raises(ValueError):
        OE.importar(origen, **_dirs(tmp_path))
    assert not (tmp_path / "raw").exists() or not any((tmp_path / "raw").iterdir())
