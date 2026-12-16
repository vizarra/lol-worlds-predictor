"""Post-mortem de un Mundial: lo que el modelo predijo antes frente a lo que pasó.

Solo se puntúan predicciones **emitidas antes del torneo**:

- Las guardadas en la tabla `predictions` en la fecha de emisión (Play-In, fase suiza y cuadro
  provisionales) y en `data/gold/crystalball_2026.json` (Crystal Ball).
- Por partida: BT, "región más fuerte" y Elo **congelados en la fecha de emisión**
  (solo datos anteriores), aplicados a todas las partidas del torneo. Se calculan
  ahora, pero con el mismo corte, así que no ven nada del torneo.

En 2026, la fase suiza y el cuadro del 11-oct eran provisionales (sorteo simulado): se
puntúan como probabilidades por equipo (avanzar, llegar a cada ronda, ser campeón),
que no dependen del sorteo concreto.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

ESPERA_MAX_SERIE = pd.Timedelta(hours=8)
RONDAS = ["cuartos", "semis", "final", "campeon"]


def _clip(p):
    return np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def log_loss(p, y) -> float:
    p, y = _clip(p), np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ----------------------------------------------------------------------------- series reales


def agrupar_series(partidas: pd.DataFrame) -> pd.DataFrame:
    """Series reales: mismo par de equipos en partidas consecutivas (≤ 8 h entre ellas).

    `partidas`: columnas date, blue, red, blue_win (claves de equipo).
    """
    d = partidas.sort_values("date")
    filas, prev_par, prev_f = [], None, None
    for r in d.itertuples(index=False):
        par = frozenset((r.blue, r.red))
        if par != prev_par or (r.date - prev_f) > ESPERA_MAX_SERIE:
            a, b = sorted(par)
            filas.append({"inicio": r.date, "a": a, "b": b, "victorias_a": 0, "victorias_b": 0})
        ganador = r.blue if r.blue_win == 1 else r.red
        filas[-1]["victorias_a" if ganador == filas[-1]["a"] else "victorias_b"] += 1
        prev_par, prev_f = par, r.date
    s = pd.DataFrame(filas, columns=["inicio", "a", "b", "victorias_a", "victorias_b"])
    s["ganador"] = np.where(s["victorias_a"] > s["victorias_b"], s["a"], s["b"])
    s["perdedor"] = np.where(s["victorias_a"] > s["victorias_b"], s["b"], s["a"])
    return s


def asignar_fases(series: pd.DataFrame, fases: dict[str, str]) -> pd.DataFrame:
    """Fase de cada serie por su fecha de inicio. Las eliminatorias se reparten en
    orden: 4 cuartos, 2 semifinales y la final (como en la validación de 2025)."""
    orden = sorted(fases, key=lambda f: pd.Timestamp(fases[f]))
    s = series.sort_values("inicio").copy()
    s["fase"] = [
        [f for f in orden if i >= pd.Timestamp(fases[f])][-1]
        if i >= pd.Timestamp(fases[orden[0]])
        else None
        for i in s["inicio"]
    ]
    s = s[s["fase"].notna()].copy()
    ko = s["fase"] == "eliminatorias"
    nombres = ["cuartos"] * 4 + ["semis"] * 2 + ["final"]
    s.loc[ko, "fase"] = nombres[: int(ko.sum())]
    return s.reset_index(drop=True)


# ----------------------------------------------------------------------------- Play-In


def puntuar_playin(campeon: pd.DataFrame, serie: pd.DataFrame, reales: pd.DataFrame) -> dict:
    """`campeon`: (blue = clave, p_blue = P(gana el Play-In)). `serie`: predicciones de
    serie con gameid "R1: …". `reales`: series de la fase 'playin'."""
    if reales.empty or campeon.empty:
        return {}
    ganador = reales.sort_values("inicio").iloc[-1]["ganador"]
    p = dict(zip(campeon["blue"], campeon["p_blue"], strict=True))
    fav = max(p, key=p.get)
    r1_pred = serie[serie["gameid"].str.startswith("R1:")]
    r1 = []
    for f in r1_pred.itertuples(index=False):
        hecho = reales[
            ((reales["a"] == f.blue) & (reales["b"] == f.red))
            | ((reales["a"] == f.red) & (reales["b"] == f.blue))
        ]
        if not hecho.empty:
            gana_blue = int(hecho.iloc[0]["ganador"] == f.blue)
            r1.append({"serie": f.gameid, "p": float(f.p_blue), "gana": gana_blue})
    return {
        "ganador": ganador,
        "favorito": fav,
        "p_favorito": float(p[fav]),
        "p_ganador_real": float(p.get(ganador, 0.0)),
        "acierto": fav == ganador,
        "r1": r1,
    }


# ----------------------------------------------------------------------------- fase suiza


def balance_suizo(reales: pd.DataFrame) -> dict[str, str]:
    """Balance final ("3-1", "0-3"…) de cada equipo en la fase suiza."""
    v = pd.concat([reales["ganador"], reales["perdedor"]])
    gana = reales["ganador"].value_counts()
    pierde = reales["perdedor"].value_counts()
    return {e: f"{int(gana.get(e, 0))}-{int(pierde.get(e, 0))}" for e in v.unique()}


def puntuar_suizo(pred: pd.DataFrame, reales: pd.DataFrame) -> dict:
    """`pred`: filas "Equipo: 3-0" … "Equipo: avanza" (blue = clave)."""
    if reales.empty or pred.empty:
        return {}
    bal = balance_suizo(reales)
    d = pred.assign(resultado=pred["gameid"].str.rsplit(": ", n=1).str[1])
    avanza = d[d["resultado"] == "avanza"]
    avanza = avanza[avanza["blue"].isin(bal)]
    y = [int(bal[e].startswith("3")) for e in avanza["blue"]]
    exacto = d[(d["resultado"] != "avanza") & d["blue"].isin(bal)]
    p_exacto = [
        float(g.loc[g["resultado"] == bal[e], "p_blue"].sum()) for e, g in exacto.groupby("blue")
    ]
    return {
        "equipos": len(avanza),
        "brier_avanza": brier(avanza["p_blue"], y),
        "log_loss_avanza": log_loss(avanza["p_blue"], y),
        "acierto_avanza": float(np.mean((avanza["p_blue"].to_numpy() > 0.5) == np.array(y, bool))),
        "p_media_balance_exacto": float(np.mean(p_exacto)) if p_exacto else float("nan"),
        "balance": bal,
    }


# ----------------------------------------------------------------------------- cuadro


def rondas_alcanzadas(reales_ko: pd.DataFrame) -> dict[str, set[str]]:
    """Equipos que llegaron a cada ronda (cuartos, semis, final) y el campeón."""
    out = {r: set() for r in RONDAS}
    for f in reales_ko.itertuples(index=False):
        out[f.fase].update({f.a, f.b})
        if f.fase == "final":
            out["campeon"].add(f.ganador)
    return out


def puntuar_cuadro(pred: pd.DataFrame, reales_ko: pd.DataFrame) -> dict:
    """`pred`: filas "Equipo: cuartos|semis|final|campeon" (blue = clave)."""
    if reales_ko.empty or pred.empty:
        return {}
    llegan = rondas_alcanzadas(reales_ko)
    d = pred.assign(ronda=pred["gameid"].str.rsplit(": ", n=1).str[1])
    out = {"por_ronda": {}}
    for r in RONDAS:
        g = d[d["ronda"] == r]
        if g.empty or not llegan[r]:
            continue
        y = g["blue"].isin(llegan[r]).astype(int)
        out["por_ronda"][r] = {"equipos": len(g), "brier": brier(g["p_blue"], y)}
    camp = d[d["ronda"] == "campeon"].set_index("blue")["p_blue"]
    if llegan["campeon"]:
        c = next(iter(llegan["campeon"]))
        out["campeon"] = c
        out["p_campeon_real"] = float(camp.get(c, 0.0))
        out["favorito"] = str(camp.idxmax())
        out["p_favorito"] = float(camp.max())
        out["puesto_del_campeon"] = int((camp > camp.get(c, 0.0)).sum()) + 1
    return out


# ----------------------------------------------------------------------------- Crystal Ball


@dataclass
class Guardada:
    """Respuesta emitida antes del torneo, leída del JSON (lo justo para `preguntas.puntuar`)."""

    id: int
    texto: str
    tipo: str
    eleccion: str


def cargar_crystalball(json_: list[dict]) -> list[Guardada]:
    return [Guardada(r["id"], r["pregunta"], r["tipo"], r["eleccion"]) for r in json_]


# ----------------------------------------------------------------------------- informe

NOMBRE_MODELO = {
    "bt": "Bradley–Terry",
    "region": "Región más fuerte",
    "elo": "Elo congelado",
    "50%": "Moneda",
}


def _pc(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f} %".replace(".", ",")


def _n(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def generar_md(s: dict) -> str:
    """docs/POSTMORTEM_<año>.md a partir de la salida de `lolml postmortem`."""
    L = [
        f"# Post-mortem de {s['torneo']}",
        "",
        f"Predicciones emitidas el **{s['emision']}** (con datos hasta el día anterior) frente a "
        f"los resultados reales (datos de Oracle's Elixir hasta el {s['datos_hasta']}). "
        "Generado con `lolml postmortem`; no se ha reentrenado nada con datos del torneo.",
        "",
        "## Por partida",
        "",
        "Modelos congelados en la fecha de emisión, aplicados a todas las partidas del torneo "
        "entre equipos de regiones distintas.",
        "",
        "| Modelo | Partidas | Log loss | Brier | Acierto | Series | Acierto por serie |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in s["por_partida"]:
        acierto = "—" if r["modelo"] == "50%" else _pc(r["precision"])
        serie = "—" if r["modelo"] == "50%" else _pc(r["precision_series"])
        L.append(
            f"| {NOMBRE_MODELO.get(r['modelo'], r['modelo'])} | {r['n']} | {_n(r['log_loss'])} | "
            f"{_n(r['brier'])} | {acierto} | {r['series']} | {serie} |"
        )
    p = s.get("playin") or {}
    if p:
        L += [
            "",
            "## Play-In",
            "",
            f"- Favorito del modelo: **{p['favorito']}** ({_pc(p['p_favorito'])}). "
            f"Ganó **{p['ganador']}**, al que el modelo daba un {_pc(p['p_ganador_real'])}. "
            + ("Acierto." if p["acierto"] else "Fallo."),
        ]
        for r in p.get("r1", []):
            L.append(
                f"- {r['serie']}: P(gana el primero) = {_pc(r['p'])}; "
                f"{'ganó el primero' if r['gana'] else 'ganó el segundo'}."
            )
    z = s.get("suizo") or {}
    if z:
        L += [
            "",
            "## Fase suiza",
            "",
            f"Probabilidades por equipo del {s['emision']}, "
            "con el sorteo de la ronda 1 aún simulado.",
            "",
            f"- ¿Avanza?: Brier {_n(z['brier_avanza'])}, log loss {_n(z['log_loss_avanza'])}, "
            f"acierto {_pc(z['acierto_avanza'])} ({z['equipos']} equipos).",
            f"- Probabilidad media que el modelo daba al balance exacto de cada equipo: "
            f"{_pc(z['p_media_balance_exacto'])}.",
            "",
            "| Equipo | Balance real |",
            "|---|---|",
        ]
        orden = sorted(z["balance"].items(), key=lambda kv: (-int(kv[1][0]), kv[1], kv[0]))
        L += [f"| {e} | {b} |" for e, b in orden]
    c = s.get("cuadro") or {}
    if c:
        L += ["", "## Eliminatorias", ""]
        if "campeon" in c:
            L.append(
                f"- Campeón: **{c['campeon']}**, puesto {c['puesto_del_campeon']} en la lista "
                f"del modelo ({_pc(c['p_campeon_real'])}). El favorito era {c['favorito']} "
                f"({_pc(c['p_favorito'])})."
            )
        for r, v in c.get("por_ronda", {}).items():
            L.append(f"- Llegar a {r}: Brier {_n(v['brier'])} ({v['equipos']} equipos).")
    cb = s.get("crystalball") or []
    if cb:
        validas = [f for f in cb if f["acierto"] is not None]
        aciertos = sum(bool(f["acierto"]) for f in validas)
        L += [
            "",
            "## Crystal Ball",
            "",
            f"**{aciertos} de {len(validas)}** respuestas acertadas"
            + (f" ({len(cb) - len(validas)} sin dato)." if len(validas) < len(cb) else ".")
            + " En las preguntas de ranking, los puntos son los del juego (1.º = máximo).",
            "",
            "| # | Pregunta | Elección del modelo | Real | |",
            "|---|---|---|---|---|",
        ]
        for f in cb:
            marca = "—" if f["acierto"] is None else ("✅" if f["acierto"] else "❌")
            pts = f" ({f['puntos']:.0f} pts)" if f.get("puntos") is not None else ""
            L.append(
                f"| {f['id']} | {f['pregunta']} | {f['eleccion']} | {f['real']}{pts} | {marca} |"
            )
    L += [
        "",
        "## Cómo leerlo",
        "",
        "- Un solo torneo es una muestra pequeña: unas decenas de partidas internacionales. "
        "El backtest 2023–2025 del README es la medida fiable; esto es la prueba en vivo.",
        f"- La fase suiza y el cuadro del {s['emision']} eran provisionales (sorteo simulado): se "
        "puntúan las probabilidades por equipo, que no dependen del sorteo concreto.",
        "",
    ]
    return "\n".join(L)
