"""Linaje (liga doméstica) de cada equipo en cada temporada.

El linaje sale de la liga doméstica de primer nivel en la que el equipo juega más
partidas ese año natural, nunca del código del torneo: las 12 partidas de
«WLDs 2026» son entre equipos de la LPL y por tanto domésticas.
Si un equipo solo aparece en internacionales un año, hereda el linaje de la
temporada más cercana (primero la anterior).
"""

import duckdb
import pandas as pd

from lolml.ligas import Liga

SIN_LINAJE = ""


def linajes_por_temporada(con: duckdb.DuckDBPyConnection, ligas: list[Liga]) -> pd.DataFrame:
    """(equipo, temporada) -> linaje, con el nº de partidas domésticas que lo sustentan."""
    domesticas = [lg for lg in ligas if lg.linaje and lg.fuente == "oracles_elixir"]
    casos = " ".join(
        f"WHEN league = '{lg.codigo}' AND year BETWEEN {lg.desde} AND {lg.hasta} THEN '{lg.linaje}'"
        for lg in domesticas
    )
    sql = f"""
        WITH t AS (
            SELECT coalesce(teamid, teamname) AS equipo, year(date) AS temporada,
                   CASE {casos} END AS linaje
            FROM oe_team
        )
        SELECT equipo, temporada, arg_max(linaje, n) AS linaje, max(n) AS partidas_dom
        FROM (SELECT equipo, temporada, linaje, count(*) AS n FROM t
              WHERE linaje IS NOT NULL AND equipo IS NOT NULL GROUP BY ALL)
        GROUP BY equipo, temporada
    """
    return con.execute(sql).df()


def asignar_linajes(partidas: pd.DataFrame, linajes: pd.DataFrame) -> pd.DataFrame:
    """Añade linaje_blue / linaje_red / internacional a cada partida.

    `internacional` = los dos linajes son conocidos y distintos.
    """
    por_equipo: dict[str, list[tuple[int, str]]] = {}
    for f in linajes.sort_values("temporada").itertuples():
        por_equipo.setdefault(f.equipo, []).append((int(f.temporada), f.linaje))

    cache: dict[tuple[str, int], str] = {}

    def linaje(equipo: str, t: int) -> str:
        clave = (equipo, t)
        if clave not in cache:
            hist = por_equipo.get(equipo, [])
            exacto = [lin for tt, lin in hist if tt == t]
            if exacto:
                cache[clave] = exacto[0]
            elif hist:  # temporada más cercana; a igual distancia, la anterior
                cache[clave] = min(hist, key=lambda x: (abs(x[0] - t), x[0] > t))[1]
            else:
                cache[clave] = SIN_LINAJE
        return cache[clave]

    t = partidas["date"].dt.year
    out = partidas.copy()
    out["linaje_blue"] = [linaje(e, a) for e, a in zip(out["blue"], t, strict=True)]
    out["linaje_red"] = [linaje(e, a) for e, a in zip(out["red"], t, strict=True)]
    conocidos = (out["linaje_blue"] != SIN_LINAJE) & (out["linaje_red"] != SIN_LINAJE)
    out["internacional"] = conocidos & (out["linaje_blue"] != out["linaje_red"])
    return out
