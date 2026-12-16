import duckdb
import pytest

from lolml import paths


@pytest.fixture(scope="session")
def con_real():
    """Conexión de solo lectura a data/lol.duckdb; salta si no se ha ingerido."""
    if not paths.DB.exists():
        pytest.skip("data/lol.duckdb no existe: ejecuta `lolml download` y `lolml ingest`")
    con = duckdb.connect(str(paths.DB), read_only=True)
    yield con
    con.close()
