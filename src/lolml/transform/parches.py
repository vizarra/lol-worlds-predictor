"""Cambios de campeones por parche, a partir de las páginas de la wiki de LoL.

Cada página tiene bloques `;{{ci|Campeón}}` con una línea `**` por cambio, escrita
casi siempre como «<atributo> increased/reduced to X from Y». La dirección sale del
verbo y del atributo:

- verbo de subida (increased, raised) = buff, de bajada (reduced, decreased,
  lowered) = nerf;
- se invierte si el atributo es de los que conviene que bajen (enfriamiento, coste,
  tiempo de lanzamiento, retardo…), salvo «cooldown reduction/refund»;
- sin verbo de dirección («changed to», «New Effect», «Removed») = neutra;
- correcciones de errores y cambios visuales, de sonido o de texto no cuentan.

Campeón en el parche: buff si hay más líneas de buff que de nerf, nerf al revés,
«ajuste» si empatan; «rework» si el bloque habla de rework o actualización jugable
o tiene ≥ 4 líneas de efecto nuevo/eliminado. Es dudoso (va al CSV de revisión) lo
que mezcla buffs y nerfs, los ajustes y los reworks.
"""

import re
from dataclasses import dataclass

import pandas as pd

from lolml.ingest.wiki_parches import parche_oe

# secciones de modos de juego que no son la Grieta del Invocador
MODOS = re.compile(
    r"aram|arena|urf|mayhem|swarm|nexus blitz|spellbook|one for all|brawl|teamfight|"
    r"tft|odyssey|doom bots|star guardian|ultra rapid|poro king|snow|hexakill|"
    r"twisted treeline|dominion|ascension|blood moon|invasion|cosmetic|skin",
    re.I,
)
CAMPEON = re.compile(r"^;\s*\{\{ci\|([^}|]+)")
SUBE = re.compile(r"\b(increased|raised|improved)\b", re.I)
BAJA = re.compile(r"\b(reduced|decreased|lowered)\b", re.I)
# atributos que conviene que bajen (el verbo se invierte)
MENOR_MEJOR = re.compile(
    r"cooldown|\bcost\b|costs\b|cast time|casting time|delay|wind-?up|windup|recharge|"
    r"lockout|channel(?:ing)? (?:time|duration)|charge time|self[- ]slow|time to|"
    r"damage taken|cast duration",
    re.I,
)
NO_INVERTIR = re.compile(r"cooldown (reduction|refund)|reduction of cooldown", re.I)
IGNORAR = re.compile(
    r"bug ?fix|\bvfx\b|\bsfx\b|visual|audio|sound|tooltip|animation|icon|splash|"
    r"voice|\bvo\b|particle|indicator|clarity|renamed|lore|recall|emote",
    re.I,
)
NEUTRA_FUERTE = re.compile(r"new effect|removed|new passive|new ability", re.I)
REWORK = re.compile(
    r"rework|gameplay update|visual and gameplay|\bvgu\b|ability overhaul|"
    r"champion update|updated champion",
    re.I,
)
TPL = re.compile(r"\{\{[^{}]*\}\}")


def _limpiar(linea: str) -> str:
    """Quita plantillas (de dentro afuera) y marcas de wiki para leer el verbo."""
    for _ in range(5):
        nuevo = TPL.sub(lambda m: " " + m.group(0)[2:-2].split("|")[-1] + " ", linea)
        if nuevo == linea:
            break
        linea = nuevo
    return re.sub(r"\[\[(?:[^]|]*\|)?([^]]*)\]\]|'''|''", r"\1", linea)


def direccion(linea: str) -> int | None:
    """+1 buff, −1 nerf, 0 neutra, None = no cuenta (bug, visual, sin contenido)."""
    if IGNORAR.search(linea):
        return None
    if not TPL.sub("", linea).strip("*:. "):  # solo el nombre de una habilidad o aspecto
        return None
    texto = _limpiar(linea.lstrip("*: ")).strip()
    if not texto:
        return None
    m_s, m_b = SUBE.search(texto), BAJA.search(texto)
    if not m_s and not m_b:
        return 0
    # el primer verbo de dirección manda; el atributo es lo que va antes
    m = min((x for x in (m_s, m_b) if x), key=lambda x: x.start())
    signo = 1 if m is m_s else -1
    atributo = texto[: m.start()]
    if MENOR_MEJOR.search(atributo) and not NO_INVERTIR.search(atributo):
        signo = -signo
    return signo


@dataclass
class Bloque:
    campeon: str
    lineas: list[str]
    cabecera: str


def bloques(texto: str) -> list[Bloque]:
    """Bloques `;{{ci|X}}` fuera de las secciones de otros modos de juego."""
    out: list[Bloque] = []
    seccion, actual = "", None
    for linea in texto.splitlines():
        if linea.startswith("="):
            seccion = linea.strip("= ").strip()
            actual = None
            continue
        m = CAMPEON.match(linea)
        if m:
            actual = None
            if not MODOS.search(seccion):
                actual = Bloque(m.group(1).strip(), [], linea)
                out.append(actual)
            continue
        if linea.startswith(";"):
            actual = None
        elif actual is not None and linea.startswith("*"):
            actual.lineas.append(linea)
    return out


def clasificar(lineas: list[str], cabecera: str = "") -> dict:
    dirs = [d for d in (direccion(x) for x in lineas if x.startswith("**")) if d is not None]
    # líneas «* Algo» de primer nivel sin «**» (p. ej. «* General»): solo para rework
    b, n = dirs.count(1), dirs.count(-1)
    a = dirs.count(0)
    fuertes = sum(bool(NEUTRA_FUERTE.search(x)) for x in lineas)
    if REWORK.search(cabecera) or any(REWORK.search(x) for x in lineas) or fuertes >= 4:
        tipo = "rework"
    elif b > n:
        tipo = "buff"
    elif n > b:
        tipo = "nerf"
    else:
        tipo = "ajuste"
    return dict(
        tipo=tipo,
        n_buff=b,
        n_nerf=n,
        n_neutra=a,
        n_cambios=b + n + a,
        dudoso=tipo in ("ajuste", "rework") or (b > 0 and n > 0),
    )


def tabla_pagina(titulo: str, destino: str, texto: str) -> pd.DataFrame:
    """Una fila por campeón con algún cambio que cuenta (las líneas se suman si el
    campeón sale en varios bloques, p. ej. el parche y un hotfix)."""
    por_campeon: dict[str, Bloque] = {}
    for bl in bloques(texto):
        if bl.campeon in por_campeon:
            por_campeon[bl.campeon].lineas += bl.lineas
            por_campeon[bl.campeon].cabecera += " " + bl.cabecera
        else:
            por_campeon[bl.campeon] = bl
    filas = []
    for c, bl in por_campeon.items():
        f = clasificar(bl.lineas, bl.cabecera)
        if f["n_cambios"] == 0 and f["tipo"] != "rework":
            continue
        filas.append(
            dict(
                campeon=c,
                parche=parche_oe(destino or titulo),
                parche_wiki=destino or titulo,
                **f,
                lineas="\n".join(bl.lineas),
            )
        )
    return pd.DataFrame(filas)


def campeon_parche(paginas: list[dict], parches_worlds: set[str]) -> pd.DataFrame:
    """Tabla campeon_parche de todas las páginas (redirecciones resueltas, sin
    duplicados: V25.01 y V25.S1.1 son la misma página)."""
    vistas, partes = set(), []
    for p in paginas:
        if not p["destino"] or p["destino"] in vistas or parche_oe(p["destino"]) is None:
            continue
        vistas.add(p["destino"])
        t = tabla_pagina(p["titulo"], p["destino"], p["texto"])
        if len(t):
            partes.append(t)
    df = pd.concat(partes, ignore_index=True)
    # 13.1 y 13.1b caen en el mismo parche de OE: se juntan
    df = df.groupby(["campeon", "parche"], as_index=False).agg(
        parche_wiki=("parche_wiki", " + ".join),
        n_buff=("n_buff", "sum"),
        n_nerf=("n_nerf", "sum"),
        n_neutra=("n_neutra", "sum"),
        rework=("tipo", lambda s: (s == "rework").any()),
        lineas=("lineas", "\n".join),
    )
    df["n_cambios"] = df[["n_buff", "n_nerf", "n_neutra"]].sum(axis=1)
    df["tipo"] = "ajuste"
    df.loc[df["n_buff"] > df["n_nerf"], "tipo"] = "buff"
    df.loc[df["n_nerf"] > df["n_buff"], "tipo"] = "nerf"
    df.loc[df["rework"], "tipo"] = "rework"
    df["dudoso"] = df["tipo"].isin(["ajuste", "rework"]) | ((df["n_buff"] > 0) & (df["n_nerf"] > 0))
    df["es_worlds"] = df["parche"].isin(parches_worlds)
    cols = ["campeon", "parche", "parche_wiki", "tipo", "n_cambios", "n_buff", "n_nerf"]
    cols += ["n_neutra", "es_worlds", "dudoso", "lineas"]
    return df[cols].sort_values(["parche", "campeon"], key=_orden_parche).reset_index(drop=True)


def _orden_parche(s: pd.Series) -> pd.Series:
    if s.name != "parche":
        return s
    partes = s.str.split(".", expand=True).astype(int)
    return partes[0] * 100 + partes[1]
