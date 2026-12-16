import csv
import json
import os
import time
from datetime import timedelta

import httpx
import pytest

from lolml.ingest import leaguepedia as L

UA = "test@ejemplo.com"


def _respuesta(filas):
    return {"cargoquery": [{"title": f} for f in filas]}


class Servidor:
    """API falsa: sirve `filas` paginadas y puede fallar las primeras veces."""

    def __init__(self, filas, fallos=(), errores_antes_de=None):
        self.filas = filas
        self.fallos = list(fallos)  # respuestas (status, json) antes de las buenas
        self.peticiones = []
        self.cortar_en = errores_antes_de  # nº de petición en la que se corta la red

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.peticiones.append(request)
        if self.cortar_en is not None and len(self.peticiones) == self.cortar_en:
            raise httpx.ConnectError("corte", request=request)
        if self.fallos:
            status, cuerpo = self.fallos.pop(0)
            return httpx.Response(status, json=cuerpo)
        q = request.url.params
        ini, n = int(q["offset"]), int(q["limit"])
        return httpx.Response(200, json=_respuesta(self.filas[ini : ini + n]))


class Reloj:
    def __init__(self):
        self.t = 0.0
        self.dormido = []

    def __call__(self):
        return self.t

    def dormir(self, s):
        self.dormido.append(s)
        self.t += s


def _cargo(tmp_path, servidor, reloj=None, intentos=4, **kw):
    reloj = reloj or Reloj()
    return L.Cargo(
        UA,
        raiz=tmp_path / "raw",
        pausa=3.0,
        intentos=intentos,
        cliente=httpx.Client(transport=httpx.MockTransport(servidor)),
        dormir=reloj.dormir,
        reloj=reloj,
        log=tmp_path / "descargas.csv",
        **kw,
    )


FILAS = [{"Team1": f"T{i}", "DateTime UTC": f"2026-10-{i % 28 + 1:02d}"} for i in range(1200)]


def _consulta(c, **kw):
    return list(c.consultar("MatchSchedule=MS", "MS.Team1, MS.DateTime_UTC", **kw))


def test_pagina_y_normaliza_campos(tmp_path):
    srv = Servidor(FILAS)
    filas = _consulta(_cargo(tmp_path, srv))
    assert len(filas) == 1200
    assert filas[0] == {"Team1": "T0", "DateTime_UTC": "2026-10-01"}
    assert [int(r.url.params["offset"]) for r in srv.peticiones] == [0, 500, 1000]
    assert all("order_by" not in r.url.params for r in srv.peticiones)
    assert srv.peticiones[0].headers["User-Agent"] == L.user_agent(UA)
    assert srv.peticiones[0].url.params["format"] == "json"


def test_caché_no_repite_peticiones(tmp_path):
    srv = Servidor(FILAS)
    _consulta(_cargo(tmp_path, srv))
    c2 = _cargo(tmp_path, srv)
    assert len(_consulta(c2)) == 1200
    assert len(srv.peticiones) == 3
    assert (c2.pedidas, c2.de_cache) == (0, 3)
    archivos = list((tmp_path / "raw" / "MatchSchedule").glob("*.json"))
    assert len(archivos) == 3


def test_reanuda_tras_un_corte(tmp_path):
    srv = Servidor(FILAS, errores_antes_de=2)
    with pytest.raises(httpx.ConnectError):
        _consulta(_cargo(tmp_path, srv, intentos=1))
    assert len(list((tmp_path / "raw").rglob("*.json"))) == 1  # la 1.ª página quedó
    assert not list((tmp_path / "raw").rglob("*.tmp"))  # nada a medias
    srv.cortar_en = None
    c2 = _cargo(tmp_path, srv)
    assert len(_consulta(c2)) == 1200
    assert (c2.pedidas, c2.de_cache) == (2, 1)  # sigue donde lo dejó


def test_ritmo_entre_peticiones(tmp_path):
    reloj = Reloj()
    _consulta(_cargo(tmp_path, Servidor(FILAS), reloj))
    assert reloj.dormido == [3.0, 3.0]  # 3 peticiones, 2 esperas


def test_reintenta_el_limite_que_llega_en_un_200(tmp_path):
    limite = (200, {"error": {"code": "ratelimited", "info": "You've exceeded your rate limit"}})
    srv = Servidor(FILAS[:10], fallos=[limite, limite, (503, {})])
    reloj = Reloj()
    c = _cargo(tmp_path, srv, reloj)
    assert len(_consulta(c)) == 10
    assert len(srv.peticiones) == 4
    assert c.pedidas == 1
    esperas = reloj.dormido
    assert len(esperas) == 3 and esperas == sorted(esperas)  # espera exponencial


def test_el_limite_persistente_acaba_en_error_y_no_cachea(tmp_path):
    limite = (200, {"error": {"code": "ratelimited", "info": "x"}})
    srv = Servidor(FILAS[:10], fallos=[limite] * 10)
    with pytest.raises(L.LimiteCargo):
        _consulta(_cargo(tmp_path, srv, intentos=3))
    assert len(srv.peticiones) == 3
    assert not list((tmp_path / "raw").rglob("*.json"))


def test_error_de_consulta_no_se_reintenta(tmp_path):
    malo = (200, {"error": {"code": "MWException", "info": "Field X not found"}})
    srv = Servidor(FILAS, fallos=[malo])
    with pytest.raises(L.ErrorCargo):
        _consulta(_cargo(tmp_path, srv))
    assert len(srv.peticiones) == 1


def test_404_no_se_reintenta(tmp_path):
    srv = Servidor(FILAS, fallos=[(404, {})])
    with pytest.raises(httpx.HTTPStatusError):
        _consulta(_cargo(tmp_path, srv))
    assert len(srv.peticiones) == 1


def test_registra_cada_pagina_descargada(tmp_path):
    _consulta(_cargo(tmp_path, Servidor(FILAS)))
    with (tmp_path / "descargas.csv").open(encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    assert [int(f["filas"]) for f in filas] == [500, 500, 200]
    assert {f["fuente"] for f in filas} == {"leaguepedia"}
    assert {f["accion"] for f in filas} == {"nuevo"}
    assert all("cargoquery" in f["url"] for f in filas)


def test_raw_guarda_la_respuesta_tal_cual(tmp_path):
    _consulta(_cargo(tmp_path, Servidor(FILAS[:3])))
    (archivo,) = (tmp_path / "raw" / "MatchSchedule").glob("*.json")
    assert json.loads(archivo.read_bytes()) == _respuesta(FILAS[:3])  # sin normalizar


def test_caducidad_refresca_y_archiva_si_cambia(tmp_path):
    srv = Servidor(FILAS[:3])
    _consulta(_cargo(tmp_path, srv))
    (archivo,) = (tmp_path / "raw" / "MatchSchedule").glob("*.json")
    viejo = time.time() - 7200
    os.utime(archivo, (viejo, viejo))

    # vigente: no se pide
    _consulta(_cargo(tmp_path, srv), caducidad=timedelta(hours=3))
    assert len(srv.peticiones) == 1

    # caducada y sin cambios: se pide, no se archiva y queda como comprobada
    c = _cargo(tmp_path, srv)
    _consulta(c, caducidad=timedelta(hours=1))
    assert len(srv.peticiones) == 2
    assert not (archivo.parent / "_historial").exists()
    assert time.time() - archivo.stat().st_mtime < 60
    _consulta(_cargo(tmp_path, srv), caducidad=timedelta(hours=1))
    assert len(srv.peticiones) == 2  # un refresco cortado no repite lo comprobado

    # caducada y con cambios: la versión previa va a _historial
    os.utime(archivo, (viejo, viejo))
    srv.filas = FILAS[:4]
    assert len(_consulta(_cargo(tmp_path, srv), caducidad=timedelta(hours=1))) == 4
    assert len(list((archivo.parent / "_historial").iterdir())) == 1


def test_clave_estable_e_independiente_del_orden():
    a = {"tables": "X", "fields": "a", "offset": "0"}
    b = {"offset": "0", "fields": "a", "tables": "X"}
    assert L.clave(a) == L.clave(b) != L.clave({**a, "offset": "500"})


def test_config_real_sin_contacto_y_con_pausa_amable():
    cfg = L.cargar_config()
    assert "contacto" not in cfg and cfg["pausa"] >= 2


def test_contacto_sale_de_la_variable_de_entorno():
    assert L.contacto({L.VAR_CONTACTO: "  yo@ejemplo.com "}) == "yo@ejemplo.com"


@pytest.mark.parametrize("entorno", [{}, {L.VAR_CONTACTO: "   "}])
def test_sin_contacto_no_se_pide_nada(entorno):
    with pytest.raises(L.SinContacto, match=L.VAR_CONTACTO):
        L.contacto(entorno)
