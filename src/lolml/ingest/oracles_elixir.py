"""Descarga de los CSV anuales de Oracle's Elixir desde su carpeta pública de Drive."""

import re
from pathlib import Path

import gdown

from lolml import paths
from lolml.ingest.descargas import (
    Descarga,
    ahora_utc,
    contar_filas_csv,
    instalar_en_raw,
    registrar,
    sha256,
)

FUENTE = "oracles_elixir"
CARPETA_DRIVE = "https://drive.google.com/drive/folders/1gLSw0RLjBbtaNy0dgnGQDAZOHIgCe-HH"
PATRON = re.compile(r"^(\d{4})_LoL_esports_match_data_from_OraclesElixir\.csv$")
ANIOS = range(2016, 2027)


def listar_drive() -> dict[int, tuple[str, str]]:
    """{año: (id de Drive, nombre de archivo)} para los CSV anuales de la carpeta."""
    archivos = gdown.download_folder(CARPETA_DRIVE, skip_download=True, quiet=True)
    if not archivos:
        raise RuntimeError(f"No se pudo listar la carpeta de Drive: {CARPETA_DRIVE}")
    out = {}
    for f in archivos:
        nombre = Path(f.path).name
        if m := PATRON.match(nombre):
            out[int(m.group(1))] = (f.id, nombre)
    return out


def descargar(anios: list[int] | None = None, forzar: bool = False) -> list[Descarga]:
    """Baja los años pedidos (por defecto 2016–2026).

    Sin `forzar`, solo baja los que faltan en raw (caché primero). Con `forzar`,
    vuelve a bajarlos y, si cambiaron, archiva la versión anterior.
    """
    anios = list(anios or ANIOS)
    destino_dir = paths.RAW_OE
    destino_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = paths.DATA / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    disponibles = listar_drive()
    faltan = [a for a in anios if a not in disponibles]
    if faltan:
        raise RuntimeError(f"Años sin CSV en la carpeta de Drive: {faltan}")

    hechas = []
    for anio in anios:
        file_id, nombre = disponibles[anio]
        destino = destino_dir / nombre
        if destino.exists() and not forzar:
            print(f"{anio}: ya en raw, se omite (usa --force o --year para refrescar)")
            continue
        url = f"https://drive.google.com/uc?id={file_id}"
        tmp = tmp_dir / nombre
        print(f"{anio}: descargando {nombre} …")
        if gdown.download(id=file_id, output=str(tmp), quiet=True) is None:
            raise RuntimeError(f"Falló la descarga de {nombre} ({url})")
        huella, filas, tam = sha256(tmp), contar_filas_csv(tmp), tmp.stat().st_size
        accion = instalar_en_raw(tmp, destino, paths.RAW_OE_HISTORIAL)
        d = Descarga(FUENTE, url, nombre, ahora_utc(), huella, filas, tam, accion)
        registrar(d)
        hechas.append(d)
        print(f"{anio}: {accion} · {filas:,} filas · {tam / 1e6:.1f} MB · {huella[:12]}")
    return hechas


def importar(
    origen: Path,
    raw_dir: Path | None = None,
    historial: Path | None = None,
    tmp_dir: Path | None = None,
    log: Path | None = None,
) -> Descarga:
    """Instala en raw un CSV anual bajado a mano (p. ej. desde el navegador).

    Para cuando Google Drive corta gdown por exceso de descargas. Sigue las mismas
    reglas que `descargar`: no sobrescribe raw, archiva la versión previa si cambió
    y deja fila en el registro. El archivo de origen no se toca (se copia).
    """
    import shutil

    origen = Path(origen)
    if not (m := PATRON.match(origen.name)):
        raise ValueError(
            f"Nombre inesperado: {origen.name!r}. Debe ser "
            "<año>_LoL_esports_match_data_from_OraclesElixir.csv, como en la carpeta de Drive."
        )
    if int(m.group(1)) not in ANIOS:
        raise ValueError(f"Año fuera de rango ({ANIOS.start}–{ANIOS.stop - 1}): {origen.name}")
    raw_dir = raw_dir or paths.RAW_OE
    historial = historial or paths.RAW_OE_HISTORIAL
    tmp_dir = tmp_dir or paths.DATA / ".tmp"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / origen.name
    shutil.copyfile(origen, tmp)
    huella, filas, tam = sha256(tmp), contar_filas_csv(tmp), tmp.stat().st_size
    accion = instalar_en_raw(tmp, raw_dir / origen.name, historial)
    d = Descarga(
        FUENTE, f"manual:{origen.name}", origen.name, ahora_utc(), huella, filas, tam, accion
    )
    registrar(d, log)
    print(f"{m.group(1)}: {accion} · {filas:,} filas · {tam / 1e6:.1f} MB · {huella[:12]}")
    return d
