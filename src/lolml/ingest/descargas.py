"""Registro de descargas: cada archivo que entra en raw deja una fila (append-only).

El registro vive en data/descargas.csv para sobrevivir a una regeneración de la
base; `lolml ingest` lo carga en la tabla DuckDB `descargas`.
"""

import csv
import hashlib
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from lolml import paths

CAMPOS = ["fuente", "url", "archivo", "fecha_utc", "sha256", "filas", "bytes", "accion"]


@dataclass
class Descarga:
    fuente: str
    url: str
    archivo: str
    fecha_utc: str
    sha256: str
    filas: int
    bytes: int
    accion: str  # nuevo | actualizado | sin_cambios


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def contar_filas_csv(path: Path) -> int:
    """Filas de datos (sin cabecera), respetando saltos de línea entre comillas."""
    # quote explícito: el sniffer no lo detecta si las primeras filas no llevan comillas
    sql = (
        "SELECT count(*) FROM read_csv(?, header = true, all_varchar = true, "
        "quote = '\"', escape = '\"')"
    )
    return duckdb.sql(sql, params=[str(path)]).fetchone()[0]


def instalar_en_raw(tmp: Path, destino: Path, historial: Path) -> str:
    """Mueve `tmp` a `destino` sin sobrescribir nunca raw.

    Si `destino` existe con el mismo contenido, descarta `tmp` ('sin_cambios').
    Si existe con contenido distinto, archiva la versión previa en `historial`
    con la fecha de su última modificación ('actualizado').
    """
    if not destino.exists():
        shutil.move(tmp, destino)
        return "nuevo"
    if sha256(destino) == sha256(tmp):
        tmp.unlink()
        return "sin_cambios"
    historial.mkdir(parents=True, exist_ok=True)
    sello = datetime.fromtimestamp(destino.stat().st_mtime, UTC).strftime("%Y%m%dT%H%M%SZ")
    archivado = historial / f"{destino.stem}__{sello}{destino.suffix}"
    shutil.move(destino, archivado)
    shutil.move(tmp, destino)
    return "actualizado"


def registrar(d: Descarga, log: Path | None = None) -> None:
    log = log or paths.DATA / "descargas.csv"
    nuevo = not log.exists()
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        if nuevo:
            w.writeheader()
        w.writerow(asdict(d))


def ahora_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
