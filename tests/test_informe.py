import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from lolml import informe as I  # noqa: E402


def test_genera_los_dos_png(tmp_path):
    res = pd.DataFrame(
        {
            "bloque": ["prueba"] * 4,
            "modelo": ["bt", "region", "elo", "50%"],
            "n": [10] * 4,
            "log_loss": [0.62, 0.66, 0.70, 0.693],
            "precision": [0.65, 0.64, 0.56, 0.48],
            "series": [5] * 4,
            "precision_series": [0.72, 0.70, 0.59, 0.52],
        }
    )
    cal = pd.DataFrame(
        {
            "modelo": ["bt", "bt", "region", "elo"],
            "p_media": [0.55, 0.75, 0.68, 0.6],
            "frecuencia": [0.54, 0.77, 0.63, 0.55],
        }
    )
    a = I.comparacion(res, tmp_path / "img" / "comparacion.png")
    b = I.calibracion(cal, tmp_path / "img" / "calibracion.png")
    c = I.comparacion(res, tmp_path / "img" / "comparacion.en.png", idioma="en")
    d = I.calibracion(cal, tmp_path / "img" / "calibracion.en.png", idioma="en")
    for p in (a, b, c, d):
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_coma_decimal():
    assert I._coma(0.6251, 3) == "0,625"


def test_coma_decimal_segun_idioma():
    assert I._coma(0.6251, 3, "en") == "0.625"
    assert I._coma(65.42, 1, "es") == "65,4"


def test_textos_en_los_dos_idiomas():
    assert set(I.TXT["es"]) == set(I.TXT["en"])
    assert set(I.NOMBRES["es"]) == set(I.NOMBRES["en"])
