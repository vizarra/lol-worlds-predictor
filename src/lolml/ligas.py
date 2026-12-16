"""Lista fija de ligas (config/ligas.toml): todos los scripts filtran con ella."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from lolml import paths


@dataclass(frozen=True)
class Liga:
    codigo: str
    region: str
    tipo: str  # primer_nivel | internacional
    desde: int
    hasta: int
    linaje: str = ""  # liga doméstica a la que pertenece; vacío = no doméstica
    fuente: str = "oracles_elixir"
    nota: str = ""


def cargar_ligas(path: Path | None = None) -> list[Liga]:
    path = path or paths.CONFIG / "ligas.toml"
    return [Liga(**d) for d in tomllib.loads(path.read_text(encoding="utf-8"))["ligas"]]


def filtro_sql(ligas: list[Liga], fuente: str = "oracles_elixir") -> str:
    """Condición SQL (sobre columnas `league` y `year`) para las ligas de una fuente."""
    conds = [
        f"(league = '{lg.codigo}' AND year BETWEEN {lg.desde} AND {lg.hasta})"
        for lg in ligas
        if lg.fuente == fuente
    ]
    return "(" + " OR ".join(conds) + ")"
