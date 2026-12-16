"""Ingesta de raw a DuckDB (tablas oe, oe_team, oe_player, descargas) y bronze."""

from pathlib import Path

import duckdb
import pandas as pd

from lolml import paths

INVENTARIO_SQL = """
SELECT year, league,
       COUNT(DISTINCT gameid) AS partidas,
       COUNT(DISTINCT CASE WHEN datacompleteness = 'complete' THEN gameid END) AS completas
FROM oe
WHERE year >= 2016
GROUP BY year, league
ORDER BY year, partidas DESC
"""


def conectar(db: Path | None = None, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    db = db or paths.DB
    db.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db), read_only=read_only)


def ingestar(
    raw_dir: Path | None = None,
    db: Path | None = None,
    bronze: Path | None = None,
    log: Path | None = None,
) -> dict[str, int]:
    """Recrea oe/oe_team/oe_player desde raw y exporta cada tabla a bronze/."""
    raw_dir = raw_dir or paths.RAW_OE
    bronze = bronze or paths.BRONZE
    log = log or paths.DATA / "descargas.csv"
    if not sorted(raw_dir.glob("*.csv")):  # no recursivo: _historial/ queda fuera
        raise FileNotFoundError(f"No hay CSV en {raw_dir}. Ejecuta `lolml download`.")
    bronze.mkdir(parents=True, exist_ok=True)
    patron = (raw_dir / "*.csv").as_posix()

    con = conectar(db)
    # quote explícito: el sniffer no lo detecta si las primeras filas no llevan comillas.
    # patch como texto: "10.10" no debe convertirse en 10.1.
    con.execute(f"""
        CREATE OR REPLACE TABLE oe AS
        SELECT * FROM read_csv_auto('{patron}', union_by_name = true, filename = true,
                                    quote = '"', escape = '"', sample_size = -1,
                                    types = {{'patch': 'VARCHAR'}})
    """)
    con.execute("CREATE OR REPLACE TABLE oe_team AS SELECT * FROM oe WHERE position = 'team'")
    con.execute("CREATE OR REPLACE TABLE oe_player AS SELECT * FROM oe WHERE position <> 'team'")

    if log.exists():
        con.execute(
            "CREATE OR REPLACE TABLE descargas AS SELECT * FROM read_csv(?, header = true)",
            [log.as_posix()],
        )

    conteos = {}
    for tabla in ("oe", "oe_team", "oe_player"):
        destino = (bronze / f"{tabla}.parquet").as_posix()
        con.execute(f"COPY {tabla} TO '{destino}' (FORMAT parquet, COMPRESSION zstd)")
        conteos[tabla] = con.execute(f"SELECT count(*) FROM {tabla}").fetchone()[0]
    con.close()
    return conteos


def inventario(db: Path | None = None, salida: Path | None = None) -> pd.DataFrame:
    """Partidas por liga y año; guarda data/inventario.csv."""
    con = conectar(db, read_only=True)
    df = con.execute(INVENTARIO_SQL).df()
    con.close()
    df.to_csv(salida or paths.DATA / "inventario.csv", index=False)
    return df
