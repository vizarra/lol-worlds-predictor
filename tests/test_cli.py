from typer.testing import CliRunner

from lolml.cli import app


def test_cli_lista_comandos():
    res = CliRunner().invoke(app, ["--help"])
    assert res.exit_code == 0
    for cmd in (
        "download",
        "ingest",
        "inventory",
        "elo",
        "swiss",
        "bracket",
        "crystalball",
        "picks",
    ):
        assert cmd in res.output


def test_ayuda_de_un_comando_sigue_funcionando():
    res = CliRunner().invoke(app, ["swiss", "--help"])
    assert res.exit_code == 0
