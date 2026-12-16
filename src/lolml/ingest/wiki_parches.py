"""Páginas de parche de la wiki de LoL (wiki.leagueoflegends.com, API de MediaWiki).

La wiki dejó Fandom en 2024 (leagueoflegends.fandom.com se quedó en V14.21); las
páginas V6.1…V26.20 viven ahora en wiki.leagueoflegends.com. Texto CC BY-SA:
atribuir a la League of Legends Wiki.

Reglas, como el cliente de Leaguepedia:
- **Caché en raw**: cada respuesta se guarda tal cual en
  data/raw/wiki_parches/<título>.json y deja fila en `descargas`.
- **Reanudable**: una página en caché no se vuelve a pedir.
- **Ritmo amable**: al menos `pausa` segundos entre peticiones; reintentos con
  espera exponencial ante 429, 5xx y errores de red.
"""

import json
import re
import time
from collections.abc import Callable
from pathlib import Path

import httpx
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from lolml import paths
from lolml.ingest.descargas import Descarga, ahora_utc, instalar_en_raw, registrar, sha256

FUENTE = "wiki_parches"
API = "https://wiki.leagueoflegends.com/en-us/api.php"
# V6.18, V13.1b, V25.S1.2, V26.20 (sin las páginas de TFT, LoR o Wild Rift)
TITULO = re.compile(r"^V(\d+)\.(S1\.)?(\d+)([a-z]?)$")


def _reintentable(e: BaseException) -> bool:
    if isinstance(e, httpx.TransportError):
        return True
    if isinstance(e, httpx.HTTPStatusError):
        return e.response.status_code == 429 or e.response.status_code >= 500
    return False


def parche_oe(titulo: str) -> str | None:
    """Título de la wiki → parche de Oracle's Elixir ('V25.S1.2' → '15.02',
    'V26.20' → '16.20', 'V13.1b' → '13.01'). Riot numera 25.x/26.x desde 2025;
    OE sigue con 15.x/16.x. Las S1.x de 2025 son los tres primeros parches."""
    m = TITULO.match(titulo)
    if not m:
        return None
    mayor, menor = int(m.group(1)), int(m.group(3))
    if mayor >= 25:
        mayor -= 10
    elif mayor > 16:
        return None
    return f"{mayor}.{menor:02d}"


class WikiParches:
    def __init__(
        self,
        contacto: str,
        raiz: Path | None = None,
        pausa: float = 1.5,
        intentos: int = 6,
        cliente: httpx.Client | None = None,
        dormir: Callable[[float], None] = time.sleep,
        reloj: Callable[[], float] = time.monotonic,
        log: Path | None = None,
    ):
        self.raiz = raiz or paths.RAW / FUENTE
        self.pausa = pausa
        self.intentos = intentos
        self.cliente = cliente or httpx.Client(timeout=60)
        self.cliente.headers["User-Agent"] = (
            f"lolml/1.0 (proyecto personal, no comercial; {contacto})"
        )
        self.dormir = dormir
        self.reloj = reloj
        self.log = log
        self._ultima: float | None = None
        self.pedidas = 0
        self.de_cache = 0

    def _get(self, params: dict) -> httpx.Response:
        def una_vez() -> httpx.Response:
            if self._ultima is not None:
                falta = self.pausa - (self.reloj() - self._ultima)
                if falta > 0:
                    self.dormir(falta)
            self._ultima = self.reloj()
            r = self.cliente.get(API, params={**params, "format": "json"})
            r.raise_for_status()
            return r

        r = Retrying(
            retry=retry_if_exception(_reintentable),
            stop=stop_after_attempt(self.intentos),
            wait=wait_exponential(multiplier=self.pausa, max=120),
            sleep=self.dormir,
            reraise=True,
        )(una_vez)
        self.pedidas += 1
        return r

    def titulos(self, prefijo: str) -> list[str]:
        """Páginas de parche con ese prefijo ('V8.'); no se cachean (índice)."""
        out, cont = [], {}
        while True:
            datos = self._get(
                {"action": "query", "list": "allpages", "apprefix": prefijo, "aplimit": "500"}
                | cont
            ).json()
            out += [p["title"] for p in datos["query"]["allpages"] if TITULO.match(p["title"])]
            if "continue" not in datos:
                return out
            cont = datos["continue"]

    def pagina(self, titulo: str) -> dict:
        """{'titulo', 'destino', 'texto'}; sigue redirecciones (V25.01 → V25.S1.1)."""
        ruta = self.raiz / f"{titulo}.json"
        if ruta.exists():
            self.de_cache += 1
            return self._leer(ruta.read_bytes(), titulo)
        params = {
            "action": "query",
            "prop": "revisions",
            "rvprop": "content|timestamp|ids",
            "rvslots": "main",
            "redirects": "1",
            "titles": titulo,
        }
        r = self._get(params)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        tmp = ruta.with_name(f".{ruta.name}.tmp")
        tmp.write_bytes(r.content)
        accion = instalar_en_raw(tmp, ruta, ruta.parent / "_historial")
        registrar(
            Descarga(
                fuente=FUENTE,
                url=str(httpx.URL(API, params=params)),
                archivo=ruta.relative_to(paths.ROOT).as_posix()
                if ruta.is_relative_to(paths.ROOT)
                else ruta.as_posix(),
                fecha_utc=ahora_utc(),
                sha256=sha256(ruta),
                filas=1,
                bytes=ruta.stat().st_size,
                accion=accion,
            ),
            self.log,
        )
        return self._leer(r.content, titulo)

    @staticmethod
    def _leer(contenido: bytes, titulo: str) -> dict:
        q = json.loads(contenido)["query"]
        p = next(iter(q["pages"].values()))
        if "missing" in p:
            return {"titulo": titulo, "destino": None, "texto": ""}
        texto = p["revisions"][0]["slots"]["main"]["*"]
        return {"titulo": titulo, "destino": p["title"], "texto": texto}


def descargar(contacto: str, mayores=range(6, 27), **kw) -> list[dict]:
    """Todas las páginas de parche de los años indicados (6 = 2016 … 26 = 2026)."""
    w = WikiParches(contacto, **kw)
    titulos = []
    for m in mayores:
        if 17 <= m <= 24:
            continue
        titulos += w.titulos(f"V{m}.")
    return [w.pagina(t) for t in sorted(set(titulos))]
