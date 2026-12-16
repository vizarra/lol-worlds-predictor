"""Controles de calidad sobre las tablas de Oracle's Elixir."""

from pathlib import Path

import duckdb
import pandas as pd

from lolml import paths

FILAS_POR_PARTIDA_SQL = """
SELECT gameid, any_value(league) AS league, any_value(year) AS year,
       any_value(datacompleteness) AS datacompleteness,
       count(*) FILTER (WHERE position = 'team')  AS filas_equipo,
       count(*) FILTER (WHERE position <> 'team') AS filas_jugador
FROM oe
GROUP BY gameid
HAVING filas_equipo <> 2 OR filas_jugador <> 10
"""


def partidas_mal_formadas(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Partidas que no tienen exactamente 2 filas de equipo y 10 de jugador."""
    return con.execute(FILAS_POR_PARTIDA_SQL).df()


def control_filas(
    con: duckdb.DuckDBPyConnection, informe: Path | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa las partidas mal formadas en (completas, parciales).

    Las completas son errores bloqueantes. Las parciales (sobre todo LPL/LDL) se
    escriben en un informe de excepciones en vez de fallar.
    """
    malas = partidas_mal_formadas(con)
    completas = malas[malas["datacompleteness"] == "complete"]
    parciales = malas[malas["datacompleteness"] != "complete"]
    informe = informe or paths.DATA / "excepciones_filas.csv"
    parciales.to_csv(informe, index=False)
    return completas, parciales
