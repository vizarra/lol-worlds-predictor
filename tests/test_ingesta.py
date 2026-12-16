import duckdb
import pytest

from lolml.ingest.duck import ingestar, inventario
from lolml.transform.calidad import control_filas

CABECERA_A = "gameid,datacompleteness,league,year,date,game,patch,side,position,teamname,result"
CABECERA_B = CABECERA_A + ",nueva_columna"  # las columnas cambian entre años


def _partida(gid, comp="complete", liga="LCK", year=2024, n_jug=10, extra=None):
    filas = []
    for side, res in (("Blue", 1), ("Red", 0)):
        equipo = f'"Equipo, {side}"'  # comillas con coma dentro
        for pos in ["top", "jng", "mid", "bot", "sup"][: n_jug // 2] + ["team"]:
            fecha = "2024-01-01 10:00:00"
            fila = f"{gid},{comp},{liga},{year},{fecha},1,10.10,{side},{pos},{equipo},{res}"
            filas.append(fila + (f",{extra}" if extra is not None else ""))
    return filas


@pytest.fixture
def entorno(tmp_path):
    raw = tmp_path / "raw"
    (raw / "_historial").mkdir(parents=True)
    (raw / "2023.csv").write_text(
        "\n".join([CABECERA_A, *_partida("g1"), *_partida("g2", "partial", "LPL", n_jug=8)]) + "\n",
        encoding="utf-8",
    )
    (raw / "2024.csv").write_text(
        "\n".join([CABECERA_B, *_partida("g3", extra=7)]) + "\n", encoding="utf-8"
    )
    # una versión archivada no debe ingerirse
    (raw / "_historial" / "2024__old.csv").write_text(
        "\n".join([CABECERA_A, *_partida("viejo")]) + "\n", encoding="utf-8"
    )
    db = tmp_path / "lol.duckdb"
    conteos = ingestar(raw, db, tmp_path / "bronze", tmp_path / "no_existe.csv")
    return tmp_path, db, conteos


def test_ingesta_union_por_nombre_y_sin_historial(entorno):
    tmp, db, conteos = entorno
    assert conteos == {"oe": 34, "oe_team": 6, "oe_player": 28}
    con = duckdb.connect(str(db), read_only=True)
    assert con.execute("select count(distinct gameid) from oe").fetchone()[0] == 3
    assert con.execute("select count(*) from oe where gameid='viejo'").fetchone()[0] == 0
    assert con.execute("select max(nueva_columna) from oe").fetchone()[0] == 7
    assert con.execute("select distinct patch from oe").fetchone()[0] == "10.10"
    assert con.execute("select distinct teamname from oe_team order by 1").fetchone()[0] == (
        "Equipo, Blue"
    )
    for t in ("oe", "oe_team", "oe_player"):
        assert (tmp / "bronze" / f"{t}.parquet").exists()


def test_control_filas_separa_completas_y_parciales(entorno):
    tmp, db, _ = entorno
    con = duckdb.connect(str(db), read_only=True)
    completas, parciales = control_filas(con, tmp / "exc.csv")
    assert completas.empty
    assert list(parciales["gameid"]) == ["g2"]
    assert (tmp / "exc.csv").exists()


def test_inventario(entorno, tmp_path):
    _, db, _ = entorno
    df = inventario(db, tmp_path / "inv.csv")
    lpl = df[df["league"] == "LPL"].iloc[0]
    assert lpl["partidas"] == 1 and lpl["completas"] == 0
    assert (tmp_path / "inv.csv").exists()


@pytest.mark.data
def test_datos_reales_2_equipos_10_jugadores(con_real, tmp_path):
    """Bloqueante en partidas completas; las parciales van a un informe."""
    completas, _ = control_filas(con_real, tmp_path / "exc.csv")
    assert completas.empty, f"Partidas completas mal formadas:\n{completas.head(20)}"
