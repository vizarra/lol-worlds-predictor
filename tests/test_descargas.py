import csv

from lolml.ingest.descargas import (
    Descarga,
    contar_filas_csv,
    instalar_en_raw,
    registrar,
    sha256,
)


def _escribir(p, texto):
    p.write_text(texto, encoding="utf-8")
    return p


def test_instalar_nuevo(tmp_path):
    tmp = _escribir(tmp_path / "t.csv", "a,b\n1,2\n")
    destino = tmp_path / "raw" / "x.csv"
    destino.parent.mkdir()
    assert instalar_en_raw(tmp, destino, tmp_path / "hist") == "nuevo"
    assert destino.read_text(encoding="utf-8") == "a,b\n1,2\n"
    assert not tmp.exists()


def test_instalar_sin_cambios_no_toca_raw(tmp_path):
    destino = _escribir(tmp_path / "x.csv", "a,b\n1,2\n")
    mtime = destino.stat().st_mtime_ns
    tmp = _escribir(tmp_path / "t.csv", "a,b\n1,2\n")
    assert instalar_en_raw(tmp, destino, tmp_path / "hist") == "sin_cambios"
    assert destino.stat().st_mtime_ns == mtime
    assert not (tmp_path / "hist").exists()


def test_instalar_actualizado_archiva_la_version_previa(tmp_path):
    destino = _escribir(tmp_path / "x.csv", "a,b\n1,2\n")
    huella_vieja = sha256(destino)
    tmp = _escribir(tmp_path / "t.csv", "a,b\n1,2\n3,4\n")
    assert instalar_en_raw(tmp, destino, tmp_path / "hist") == "actualizado"
    archivados = list((tmp_path / "hist").iterdir())
    assert len(archivados) == 1 and sha256(archivados[0]) == huella_vieja
    assert destino.read_text(encoding="utf-8").endswith("3,4\n")


def test_contar_filas_respeta_comillas(tmp_path):
    p = _escribir(tmp_path / "c.csv", 'a,b\n1,"linea\npartida"\n2,x\n')
    assert contar_filas_csv(p) == 2


def test_contar_filas_con_comillas_tardias(tmp_path):
    # Caso real (2021): la primera celda con comillas aparece pasada la muestra del sniffer
    lineas = ["a,b,c"] + [f"{i},x,y" for i in range(30_000)] + ['1,"Univ, Irvine",z']
    p = _escribir(tmp_path / "c.csv", "\n".join(lineas) + "\n")
    assert contar_filas_csv(p) == 30_001


def test_registrar_append(tmp_path):
    log = tmp_path / "descargas.csv"
    d = Descarga("f", "u", "a.csv", "2026-01-01T00:00:00+00:00", "abc", 3, 10, "nuevo")
    registrar(d, log)
    registrar(d, log)
    filas = list(csv.DictReader(log.open(encoding="utf-8")))
    assert len(filas) == 2 and filas[0]["sha256"] == "abc" and filas[1]["filas"] == "3"
