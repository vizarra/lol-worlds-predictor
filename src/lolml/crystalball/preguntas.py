"""Las 18 preguntas de la Crystal Ball sobre un `Resumen` (simulado o real).

- Ranking: cada candidato puntúa 50/20/10 si acaba 1.º/2.º/3.º; se elige el de
  más puntos esperados. Empates en una simulación: se rompen al azar.
- Opción (sí/no o valor): la opción más probable.
Con el resumen real (n = 1) las mismas funciones dan la respuesta correcta.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from lolml.crystalball.internacionales import p_alguna, p_alguna_muestras
from lolml.crystalball.resumen import Resumen

PUNTOS = (50, 20, 10)
ROLES_ES = ("Calle superior", "Jungla", "Calle central", "ADC", "Apoyo")


@dataclass
class Respuesta:
    id: int
    texto: str
    tipo: str  # "ranking" (puntos esperados) | "opcion" (probabilidad)
    opciones: list[tuple[str, float]]  # de mejor a peor
    detalle: dict = field(default_factory=dict)
    muestras: np.ndarray | None = field(default=None, repr=False)  # por torneo; no va al JSON

    @property
    def eleccion(self) -> str:
        return self.opciones[0][0]

    def valor(self, etiqueta: str) -> float:
        return dict(self.opciones).get(etiqueta, 0.0)


def ranking(
    id_: int,
    texto: str,
    valores: np.ndarray,
    etiquetas: list[str],
    rng: np.random.Generator,
    mayor: bool = True,
    elegible: np.ndarray | None = None,
    puntos=PUNTOS,
) -> Respuesta:
    v = np.asarray(valores, float) if mayor else -np.asarray(valores, float)
    v = np.where(np.isnan(v), -np.inf, v)
    if elegible is not None:
        v = np.where(elegible, v, -np.inf)
    ruido = rng.random(v.shape) * 1e-9 * (1 + np.abs(np.where(np.isfinite(v), v, 0)))
    puntos = tuple(puntos)[: v.shape[1]]  # menos candidatos que puestos premiados
    orden = np.argsort(-(v + ruido), axis=1)[:, : len(puntos)]
    validos = np.take_along_axis(v, orden, axis=1) > -np.inf
    n, K = v.shape
    ep = np.zeros(K)
    probs = []
    for k, pts in enumerate(puntos):
        pk = np.bincount(orden[:, k][validos[:, k]], minlength=K) / n
        ep += pts * pk
        probs.append(pk)
    orden_ep = np.argsort(-ep, kind="stable")
    det = {etiquetas[i]: tuple(round(float(p[i]), 4) for p in probs) for i in orden_ep[:10]}
    return Respuesta(
        id_, texto, "ranking", [(etiquetas[i], float(ep[i])) for i in orden_ep], {"P(1/2/3)": det}
    )


def opcion(id_: int, texto: str, probs: dict[str, float], **detalle) -> Respuesta:
    ops = sorted(probs.items(), key=lambda x: -x[1])
    return Respuesta(id_, texto, "opcion", [(k, float(v)) for k, v in ops], detalle)


def _tramo(x: np.ndarray, tramos: list[tuple[str, float, float]]) -> dict[str, float]:
    return {et: float(((x >= lo) & (x <= hi)).mean()) for et, lo, hi in tramos}


def responder(
    r: Resumen,
    cfg: dict,
    rng: np.random.Generator,
    tasas: dict | None = None,
    sigma_distintos: float = 0.0,
) -> list[Respuesta]:
    """Las 18 respuestas. `tasas`: {'p9': (k, n), 'p10': (k, n)} partidas reales de
    internacionales que superan el umbral; sin ellas (torneo real) se usa el máximo
    observado en el propio resumen. `sigma_distintos`: error de calibración del nº de
    campeones distintos que se suma a cada torneo simulado (P18)."""
    q = cfg["preguntas"]
    out = []
    lin = np.array(r.linaje)
    jug = r.jugadores
    ixj = {p: i for i, p in enumerate(jug)}
    ixe = {e: i for i, e in enumerate(r.equipos)}

    # 1. regiones distintas en eliminatorias
    nreg = sum((r.ko & (lin == L)[None, :]).any(axis=1) for L in np.unique(lin))
    out.append(
        opcion(
            1,
            "Regiones distintas en eliminatorias",
            _tramo(nreg, [("2", 0, 2), ("3", 3, 3), ("4", 4, 4), ("5+", 5, np.inf)]),
            media=float(np.mean(nreg)),
        )
    )

    # 2. algún equipo de la LCS en eliminatorias
    lcs = (r.ko & (lin == q["p2"]["linaje"])[None, :]).any(axis=1)
    out.append(
        opcion(
            2,
            "¿Algún equipo de la LCS en eliminatorias?",
            {"Sí": float(lcs.mean()), "No": float(1 - lcs.mean())},
        )
    )

    # 3. HLE o T1 acaba mejor
    a, b = q["p3"]["equipos"]
    ea, eb = r.etapa[:, ixe[a]], r.etapa[:, ixe[b]]
    out.append(
        opcion(
            3,
            f"¿{a} o {b} acaba mejor?",
            {a: float((ea > eb).mean()), b: float((eb > ea).mean())},
            empate=float((ea == eb).mean()),
        )
    )

    # 4. cara a cara: quién hace más kills totales (100 pts)
    pa, pb = q["p4"]["cara_a_cara"]
    ka = r.kills[:, ixj[pa]] if pa in ixj else np.full(r.n, -1.0)
    kb = r.kills[:, ixj[pb]] if pb in ixj else np.full(r.n, -1.0)
    out.append(
        opcion(
            4,
            f"¿{pa} o {pb}: más kills totales?",
            {pa: float((ka > kb).mean()), pb: float((kb > ka).mean())},
            empate=float((ka == kb).mean()),
            **{f"kills medias {pa}": float(ka.mean()), f"kills medias {pb}": float(kb.mean())},
        )
    )

    # 5. Faker llega a 700 kills en Worlds
    p5 = q["p5"]
    if p5["jugador"] in ixj:
        k = r.kills[:, ixj[p5["jugador"]]]
        si = float((p5["base"] + k >= p5["objetivo"]).mean())
        det = {
            "kills en el torneo (media)": float(k.mean()),
            "necesita": p5["objetivo"] - p5["base"],
        }
    else:
        si, det = 0.0, {"aviso": f"{p5['jugador']} no juega"}
    out.append(
        opcion(
            5,
            f"¿{p5['jugador']} llega a {p5['objetivo']} kills en Worlds?",
            {"Sí": si, "No": 1 - si},
            **det,
        )
    )

    # 6–8. jugadores sobre los totales del torneo
    kda = (r.kills + r.asistencias) / np.maximum(r.muertes, 1)
    out.append(ranking(6, "Mejor KDA (K+A)/max(M,1)", kda, jug, rng, elegible=r.partidas_j > 0))
    dpg = np.divide(r.dano, r.partidas_j, out=np.full(r.dano.shape, np.nan), where=r.partidas_j > 0)
    out.append(ranking(7, "Más daño medio por partida", dpg, jug, rng))
    kp = np.divide(
        r.kills + r.asistencias,
        r.kills_equipo,
        out=np.full(r.kills.shape, np.nan),
        where=r.kills_equipo > 0,
    )
    out.append(ranking(8, "Más participación en kills", kp, jug, rng))
    # comparación: ¿cambia la elección si se exige un mínimo de partidas?
    minimo_j = q.get("jugadores", {}).get("minimo_comparar")
    if minimo_j:
        eleg = r.partidas_j >= minimo_j
        for resp, val in zip(out[-3:], (kda, dpg, kp), strict=True):
            alt = ranking(resp.id, resp.texto, val, jug, rng, elegible=eleg)
            resp.detalle[f"con mínimo {minimo_j}"] = (
                f"{alt.eleccion} ({alt.opciones[0][1]:.1f} pts)"
            )

    # 9–10. alguna partida supera el umbral: tasa por partida de los internacionales
    for id_, clave, maximo, texto in (
        (9, "p9", r.max_kills, "kills en una partida"),
        (10, "p10", r.max_cs, "de CS en una partida"),
    ):
        umbral = q[clave]["umbral"]
        modelo = float((maximo >= umbral).mean())
        if clave == "p9" and r.p_kills_umbral is not None:  # modelo del máximo por partida
            ps = r.p_kills_umbral
            si = float(ps.mean())
            det = {
                "IC90": f"[{np.quantile(ps, 0.05):.0%}, {np.quantile(ps, 0.95):.0%}]",
                "P(Sí) del simulador de jugadores": modelo,
            }
            dudosa = q[clave].get("zona_dudosa")
            if (
                dudosa and not q[clave].get("respuesta_fija") and dudosa[0] <= si <= dudosa[1]
            ):  # casi empate: respuesta fijada
                det["zona dudosa"] = f"{dudosa[0]:.0%}–{dudosa[1]:.0%} → {q[clave]['si_dudosa']}"
                fija = q[clave]["si_dudosa"]
                otra = "Sí" if fija == "No" else "No"
                out.append(
                    Respuesta(
                        id_,
                        f"¿Alguien llega a ≥{umbral} {texto}?",
                        "opcion",
                        [
                            (fija, 1 - si if fija == "No" else si),
                            (otra, si if fija == "No" else 1 - si),
                        ],
                        det,
                    )
                )
                continue
        elif tasas and isinstance(tasas.get(clave), dict):  # muestras de la tasa (Poisson)
            ps = p_alguna_muestras(tasas[clave]["tasa"], r.n_partidas)
            si = float(ps.mean())
            det = {
                "IC90": f"[{np.quantile(ps, 0.05):.0%}, {np.quantile(ps, 0.95):.0%}]",
                "efecto Worlds (log, mediana [IC90])": tasas[clave]["worlds"],
                "P(Sí) del simulador": modelo,
            }
        elif tasas and clave in tasas:
            k, n = tasas[clave]
            si = float(p_alguna(k, n, r.n_partidas).mean())
            det = {
                "tasa por partida": k / n,
                "partidas de referencia": n,
                "P(Sí) del simulador": modelo,
            }
        else:
            si, det = modelo, {}
        resp = opcion(id_, f"¿Alguien llega a ≥{umbral} {texto}?", {"Sí": si, "No": 1 - si}, **det)
        fija = q[clave].get("respuesta_fija")
        if fija:  # decisión manual: la fijada va primero y se deja la nota
            resp.opciones = sorted(resp.opciones, key=lambda x: x[0] != fija)
            resp.detalle["nota"] = q[clave].get("nota", "respuesta fijada a mano")
        out.append(resp)
    despues = r.n_partidas - r.antes_32
    out.append(
        opcion(
            11,
            "¿Más partidas antes o después del minuto 32?",
            {
                "Antes": float((r.antes_32 > despues).mean()),
                "Después": float((despues > r.antes_32).mean()),
            },
            empate=float((despues == r.antes_32).mean()),
            fraccion_antes=float((r.antes_32 / r.n_partidas).mean()),
        )
    )

    # 12. equipo que gana la partida más corta
    out.append(
        ranking(
            12, "Equipo que gana la partida más corta", r.min_victoria, r.equipos, rng, mayor=False
        )
    )

    # 13. rol del MVP de la final
    pm = r.p_mvp_rol.mean(axis=0)
    out.append(opcion(13, "Rol del MVP de la final", dict(zip(ROLES_ES, pm, strict=True))))

    # 14–16. campeones
    camp = r.campeones
    presencia = (r.picks + r.bans) / r.n_partidas[:, None]
    out.append(ranking(14, "Campeón con más presencia", presencia, camp, rng))
    minimo = q["campeones"]["minimo_partidas"]
    wr = np.divide(r.victorias_c, r.picks, out=np.full(r.picks.shape, np.nan), where=r.picks > 0)
    out.append(
        ranking(
            15, f"Mejor winrate (≥{minimo} partidas)", wr, camp, rng, elegible=r.picks >= minimo
        )
    )
    mpp = np.divide(r.muertes_c, r.picks, out=np.full(r.picks.shape, np.nan), where=r.picks > 0)
    out.append(
        ranking(
            16,
            f"Más muertes medias (≥{minimo} partidas)",
            mpp,
            camp,
            rng,
            elegible=r.picks >= minimo,
        )
    )

    # 17. Teemo
    p17 = q["p17"]
    ic = camp.index(p17["campeon"]) if p17["campeon"] in camp else None
    si = float((r.picks[:, ic] > 0).mean()) if ic is not None else 0.0
    out.append(opcion(17, f"¿Se elige a {p17['campeon']}?", {p17["si"]: si, p17["no"]: 1 - si}))

    # 18. campeones distintos
    tramos = [(t["etiqueta"], t["desde"], t["hasta"]) for t in q["p18"]["tramos"]]
    distintos = r.distintos.astype(float)
    if sigma_distintos > 0:
        distintos = np.round(distintos + rng.normal(0.0, sigma_distintos, r.n))
    det18 = {
        "media": float(distintos.mean()),
        "p_exactamente_120": float((distintos == 120).mean()),
    }
    if sigma_distintos > 0:
        det18["σ de calibración añadida"] = float(sigma_distintos)
        det18["sin ella"] = max(_tramo(r.distintos, tramos).items(), key=lambda x: x[1])[0]
    out.append(opcion(18, "Campeones distintos jugados", _tramo(distintos, tramos), **det18))
    out[-1].muestras = distintos
    return out


def distribuciones(r: Resumen, cfg: dict, resp: list[Respuesta]) -> pd.DataFrame:
    """Una fila por torneo con lo que necesitan los gráficos del informe: kills de los
    jugadores de la P4 y la P5, partidas, partidas antes del minuto 32 y campeones
    distintos de la P18 (con el mismo ruido de calibración con que se respondió)."""
    q = cfg["preguntas"]
    ixj = {p: i for i, p in enumerate(r.jugadores)}
    df = pd.DataFrame(
        {
            "sim": np.arange(r.n),
            "n_partidas": r.n_partidas.astype(int),
            "antes_32": r.antes_32.astype(int),
            "distintos": next(x for x in resp if x.id == 18).muestras.astype(int),
        }
    )
    for jugador in [*q["p4"]["cara_a_cara"], q["p5"]["jugador"]]:
        if jugador in ixj:
            df[f"kills_{jugador}"] = r.kills[:, ixj[jugador]].astype(int)
    return df


def puntuar(modelo: list[Respuesta], real: list[Respuesta]) -> list[dict]:
    """Aciertos de las elecciones del modelo frente a la respuesta real."""
    filas = []
    for m, r in zip(modelo, real, strict=True):
        valor = r.valor(m.eleccion)
        acierto = valor == (PUNTOS[0] if m.tipo == "ranking" else 1.0)
        filas.append(
            {
                "id": m.id,
                "eleccion": m.eleccion,
                "real": r.eleccion,
                "acierto": bool(acierto),
                "puntos": valor if m.tipo == "ranking" else None,
            }
        )
    return filas
