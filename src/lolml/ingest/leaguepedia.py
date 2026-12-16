"""Cliente Cargo de Leaguepedia (lol.fandom.com/api.php, `action=cargoquery`).

Datos CC BY-SA (atribuir a Leaguepedia). Reglas:

- **Caché en raw**: cada página de resultados (consulta + offset) se guarda tal
  cual llega en data/raw/leaguepedia/<tabla>/<sha1 de los parámetros>.json y deja
  fila en `descargas`. Escritura atómica (archivo temporal + movimiento), así que un
  corte nunca deja una página a medias.
- **Reanudable**: una página en caché no se vuelve a pedir. Si la descarga se
  corta, al relanzarla las páginas hechas salen de la caché y se sigue por la
  primera que falte.
- **Torneos en curso**: con `caducidad`, una página más antigua se vuelve a pedir;
  si cambió, la versión previa va a `_historial/`. Si no cambió, se actualiza su
  fecha de modificación (= última comprobación), para que un refresco cortado
  también se reanude sin repetir lo ya comprobado.
- **Ritmo amable**: al menos `pausa` segundos entre peticiones reales, sin
  `order_by`. El límite de peticiones llega como error dentro de un HTTP 200
  (`ratelimited`): se reintenta con espera exponencial, igual que los 5xx y 429.
"""

import hashlib
import json
import os
import time
import tomllib
from collections.abc import Callable, Iterator, Mapping
from datetime import timedelta
from pathlib import Path

import httpx
from tenacity import (
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from lolml import paths
from lolml.ingest.descargas import Descarga, ahora_utc, instalar_en_raw, registrar, sha256

FUENTE = "leaguepedia"
API = "https://lol.fandom.com/api.php"
LIMITE = 500  # máximo de filas por petición sin cuenta


class ErrorCargo(RuntimeError):
    """Error de la consulta (campos o tablas mal escritos): no se reintenta."""


class LimiteCargo(RuntimeError):
    """Límite de peticiones de la API: se reintenta con espera."""


def _reintentable(e: BaseException) -> bool:
    if isinstance(e, LimiteCargo | httpx.TransportError):
        return True
    if isinstance(e, httpx.HTTPStatusError):
        return e.response.status_code == 429 or e.response.status_code >= 500
    return False


VAR_CONTACTO = "LOLML_CONTACTO"


class SinContacto(RuntimeError):
    """Falta la variable de entorno con el contacto que va en el User-Agent."""


def cargar_config(path: Path | None = None) -> dict:
    path = path or paths.CONFIG / "leaguepedia.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))


def contacto(entorno: Mapping[str, str] | None = None) -> str:
    """Contacto para el User-Agent (identificarse es parte del ritmo amable).

    Sale de la variable de entorno LOLML_CONTACTO, nunca de un archivo versionado.
    Sin ella no se pide nada a las wikis.
    """
    entorno = os.environ if entorno is None else entorno
    valor = entorno.get(VAR_CONTACTO, "").strip()
    if not valor:
        raise SinContacto(
            f"Define {VAR_CONTACTO} con un email o URL de contacto antes de pedir datos a "
            f"Leaguepedia o a la wiki de LoL (va en el User-Agent). Ejemplo en PowerShell: "
            f'$env:{VAR_CONTACTO} = "tu-email@ejemplo.com"'
        )
    return valor


def user_agent(contacto: str) -> str:
    return f"lolml/1.0 (proyecto personal, no comercial; {contacto})"


def clave(params: dict) -> str:
    """Huella estable de una petición (independiente del orden de los parámetros)."""
    return hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()


def _relativa(ruta: Path) -> str:
    return (ruta.relative_to(paths.ROOT) if ruta.is_relative_to(paths.ROOT) else ruta).as_posix()


def normalizar(fila: dict) -> dict:
    """Cargo devuelve los nombres de campo con espacios ('DateTime UTC')."""
    return {k.replace(" ", "_"): v for k, v in fila.items()}


class Cargo:
    def __init__(
        self,
        contacto: str,
        raiz: Path | None = None,
        pausa: float = 3.0,
        intentos: int = 6,
        espera_max: float = 300.0,
        cliente: httpx.Client | None = None,
        dormir: Callable[[float], None] = time.sleep,
        reloj: Callable[[], float] = time.monotonic,
        log: Path | None = None,
    ):
        self.raiz = raiz or paths.RAW / FUENTE
        self.pausa = pausa
        self.intentos = intentos
        self.espera_max = espera_max
        self.cliente = cliente or httpx.Client(timeout=60)
        self.cliente.headers["User-Agent"] = user_agent(contacto)
        self.dormir = dormir
        self.reloj = reloj
        self.log = log
        self._ultima: float | None = None
        self.pedidas = 0
        self.de_cache = 0

    # ------------------------------------------------------------------ red

    def _esperar_turno(self) -> None:
        if self._ultima is not None:
            falta = self.pausa - (self.reloj() - self._ultima)
            if falta > 0:
                self.dormir(falta)
        self._ultima = self.reloj()

    def _pedir_una_vez(self, params: dict) -> bytes:
        self._esperar_turno()
        r = self.cliente.get(API, params={**params, "format": "json"})
        r.raise_for_status()
        datos = r.json()
        if "error" in datos:
            codigo = datos["error"].get("code", "")
            if codigo == "ratelimited":
                raise LimiteCargo(datos["error"].get("info", codigo))
            raise ErrorCargo(f"{codigo}: {datos['error'].get('info', '')}")
        if "cargoquery" not in datos:
            raise ErrorCargo(f"Respuesta sin 'cargoquery': {list(datos)}")
        return r.content

    def _pedir(self, params: dict) -> bytes:
        reintentos = Retrying(
            retry=retry_if_exception(_reintentable),
            stop=stop_after_attempt(self.intentos),
            wait=wait_exponential(multiplier=self.pausa, max=self.espera_max),
            sleep=self.dormir,
            reraise=True,
        )
        contenido = reintentos(self._pedir_una_vez, params)
        self.pedidas += 1
        return contenido

    # ---------------------------------------------------------------- caché

    def _ruta(self, params: dict) -> Path:
        tabla = params["tables"].split(",")[0].split("=")[0].strip()
        return self.raiz / tabla / f"{clave(params)}.json"

    def _vigente(self, ruta: Path, caducidad: timedelta | None) -> bool:
        if not ruta.exists():
            return False
        if caducidad is None:
            return True
        return time.time() - ruta.stat().st_mtime < caducidad.total_seconds()

    def pagina(self, params: dict, caducidad: timedelta | None = None) -> list[dict]:
        """Filas (normalizadas) de una página; de la caché si está vigente."""
        ruta = self._ruta(params)
        if self._vigente(ruta, caducidad):
            self.de_cache += 1
            return self._filas(ruta.read_bytes())
        contenido = self._pedir(params)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        tmp = ruta.with_name(f".{ruta.name}.tmp")
        tmp.write_bytes(contenido)
        accion = instalar_en_raw(tmp, ruta, ruta.parent / "_historial")
        if accion == "sin_cambios":
            os.utime(ruta)  # fecha de modificación = última comprobación
        filas = self._filas(contenido)
        registrar(
            Descarga(
                fuente=FUENTE,
                url=str(httpx.URL(API, params=params)),
                archivo=_relativa(ruta),
                fecha_utc=ahora_utc(),
                sha256=sha256(ruta),
                filas=len(filas),
                bytes=ruta.stat().st_size,
                accion=accion,
            ),
            self.log,
        )
        return filas

    @staticmethod
    def _filas(contenido: bytes) -> list[dict]:
        return [normalizar(x["title"]) for x in json.loads(contenido)["cargoquery"]]

    # ------------------------------------------------------------- consulta

    def consultar(
        self,
        tables: str,
        fields: str,
        where: str = "",
        join_on: str = "",
        group_by: str = "",
        limite: int = LIMITE,
        caducidad: timedelta | None = None,
    ) -> Iterator[dict]:
        """Todas las filas de una consulta, paginando de `limite` en `limite`."""
        offset = 0
        while True:
            params = {"action": "cargoquery", "tables": tables, "fields": fields}
            opcionales = {"where": where, "join_on": join_on, "group_by": group_by}
            params |= {k: v for k, v in opcionales.items() if v}
            params |= {"limit": str(limite), "offset": str(offset)}
            filas = self.pagina(params, caducidad)
            yield from filas
            if len(filas) < limite:
                return
            offset += limite
