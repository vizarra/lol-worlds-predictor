"""Elo por partida (línea base del plan) y probabilidad de serie.

Sin fuga de información:
- para cada partida se guarda el rating *previo* (`elo_*_pre`), calculado solo
  con partidas anteriores en orden (fecha, nº de partida en la serie);
- la ventaja del lado azul de cada temporada se estima con las temporadas
  anteriores (estimación expansiva), nunca con la propia.

Temporada = año natural de la fecha: la regresión a la media se aplica en la
primera partida de cada equipo tras el 1 de enero. El `year` de OE se mantiene
como etiqueta para inventario y estadísticas.
"""

import math
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, fields
from pathlib import Path

import duckdb
import pandas as pd

from lolml import paths
from lolml.ligas import Liga, filtro_sql


@dataclass(frozen=True)
class ParamsElo:
    k: float = 24.0
    alpha: float = 0.25  # regresión a la media al cambiar de temporada (0 = ninguna)
    media: float = 1500.0
    ventaja_azul_inicial: float = 0.0  # puntos Elo si no hay temporadas previas


# ----------------------------------------------------------------------------- núcleo


def esperado(ra: float, rb: float, ventaja: float = 0.0) -> float:
    """P(A gana una partida); `ventaja` se suma a A (p. ej. si A juega en azul)."""
    return 1.0 / (1.0 + 10.0 ** ((rb - ra - ventaja) / 400.0))


def actualizar(
    ra: float, rb: float, gana_a: bool, k: float, ventaja: float = 0.0
) -> tuple[float, float]:
    delta = k * ((1.0 if gana_a else 0.0) - esperado(ra, rb, ventaja))
    return ra + delta, rb - delta


def p_serie(p: float, bo: int) -> float:
    """P(ganar una serie al mejor de `bo`) con partidas independientes de prob. `p`."""
    if bo == 1:
        return p
    if bo == 3:
        return p * p * (3 - 2 * p)
    if bo == 5:
        return p**3 * (10 - 15 * p + 6 * p * p)
    raise ValueError(f"best-of no soportado: {bo}")


def winrate_a_puntos(p: float) -> float:
    """Convierte un winrate (p. ej. del lado azul) en puntos Elo equivalentes.

    Se acota a [0,1 %, 99,9 %] para que una muestra pequeña con 0 % o 100 % no diverja.
    """
    p = min(max(p, 0.001), 0.999)
    return 400.0 * math.log10(p / (1.0 - p))


def winrate_azul(partidas: pd.DataFrame) -> pd.DataFrame:
    """Winrate del lado azul por temporada (año natural)."""
    g = partidas.groupby("temporada")["blue_win"].agg(ganadas="sum", partidas="count")
    g["winrate"] = g["ganadas"] / g["partidas"]
    return g.reset_index()


def ventaja_azul_expansiva(partidas: pd.DataFrame, inicial: float = 0.0) -> dict[int, float]:
    """Ventaja azul (puntos Elo) de cada temporada, usando SOLO las anteriores."""
    out, ganadas, jugadas = {}, 0, 0
    for fila in winrate_azul(partidas).sort_values("temporada").itertuples():
        out[int(fila.temporada)] = winrate_a_puntos(ganadas / jugadas) if jugadas else inicial
        ganadas += int(fila.ganadas)
        jugadas += int(fila.partidas)
    return out


def calcular_elo(
    partidas: pd.DataFrame,
    params: ParamsElo,
    ventajas: dict[int, float] | None = None,
) -> pd.DataFrame:
    """Recorre las partidas en orden y devuelve una fila por partida con el Elo previo.

    `partidas` necesita: gameid, date, game, blue, red, blue_win.
    """
    df = partidas.sort_values(["date", "game", "gameid"], kind="stable").reset_index(drop=True)
    df["temporada"] = df["date"].dt.year
    if ventajas is None:
        ventajas = ventaja_azul_expansiva(df, params.ventaja_azul_inicial)
    rating: dict[str, float] = {}
    temporada: dict[str, int] = {}

    def previo(equipo: str, t: int) -> float:
        r = rating.get(equipo, params.media)
        if equipo in temporada and temporada[equipo] != t:
            r = params.media + (1.0 - params.alpha) * (r - params.media)
        temporada[equipo] = t
        return r

    pre_b, pre_r, p_b, vent = [], [], [], []
    for b, r, t, gana_b in zip(df["blue"], df["red"], df["temporada"], df["blue_win"], strict=True):
        v = ventajas.get(int(t), params.ventaja_azul_inicial)
        rb, rr = previo(b, t), previo(r, t)
        pre_b.append(rb)
        pre_r.append(rr)
        p_b.append(esperado(rb, rr, v))
        vent.append(v)
        rating[b], rating[r] = actualizar(rb, rr, bool(gana_b), params.k, v)

    return df.assign(elo_blue_pre=pre_b, elo_red_pre=pre_r, ventaja_azul=vent, p_blue=p_b)


def ratings_finales(elo: pd.DataFrame, params: ParamsElo) -> pd.DataFrame:
    """Rating de cada equipo tras su última partida (sin regresión pendiente)."""
    filas = []
    for lado, otro in (("blue", "red"), ("red", "blue")):
        d = elo[["date", "gameid", "league", lado, f"elo_{lado}_pre", f"elo_{otro}_pre"]].copy()
        d.columns = ["date", "gameid", "league", "equipo", "pre", "pre_rival"]
        gana = elo["blue_win"] if lado == "blue" else 1 - elo["blue_win"]
        v = elo["ventaja_azul"] if lado == "blue" else -elo["ventaja_azul"]
        e = 1.0 / (1.0 + 10.0 ** ((d["pre_rival"] - d["pre"] - v) / 400.0))
        d["post"] = d["pre"] + params.k * (gana - e)
        filas.append(d)
    todo = pd.concat(filas).sort_values(["date", "gameid"])
    ult = todo.groupby("equipo").tail(1)
    partidas = todo.groupby("equipo").size().rename("partidas")
    out = ult.set_index("equipo")[["post", "date", "league"]].join(partidas)
    out.columns = ["elo", "ultima_partida", "ultima_liga", "partidas"]
    return out.sort_values("elo", ascending=False).reset_index()


# ----------------------------------------------------------------------------- métricas


def log_loss(p: Iterable[float], y: Iterable[int], eps: float = 1e-12) -> float:
    total, n = 0.0, 0
    for pi, yi in zip(p, y, strict=True):
        pi = min(max(pi, eps), 1 - eps)
        total -= math.log(pi) if yi else math.log(1 - pi)
        n += 1
    return total / n


def metricas_por_temporada(elo: pd.DataFrame) -> pd.DataFrame:
    """Log loss, Brier y acierto del Elo (con elo_pre) por temporada.

    `log_loss_azul` es la referencia de predecir siempre la ventaja azul sin Elo.
    """
    filas = []
    for t, g in elo.groupby("temporada"):
        y = g["blue_win"].astype(int)
        p0 = esperado(0.0, 0.0, float(g["ventaja_azul"].iloc[0]))
        filas.append(
            {
                "temporada": int(t),
                "partidas": len(g),
                "log_loss": log_loss(g["p_blue"], y),
                "log_loss_azul": log_loss([p0] * len(g), y),
                "brier": float(((g["p_blue"] - y) ** 2).mean()),
                "acierto": float(((g["p_blue"] > 0.5) == (y == 1)).mean()),
                "winrate_azul": float(y.mean()),
                "ventaja_azul_pts": float(g["ventaja_azul"].iloc[0]),
            }
        )
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------- datos

PARTIDAS_SQL = """
WITH t AS (
    SELECT gameid, date, game, league, year, side, result,
           coalesce(teamid, teamname) AS equipo, teamname
    FROM oe_team
    WHERE {filtro}
)
SELECT gameid,
       any_value(date) AS date, any_value(game) AS game,
       any_value(league) AS league, any_value(year) AS year,
       max(equipo)   FILTER (WHERE side = 'Blue') AS blue,
       max(equipo)   FILTER (WHERE side = 'Red')  AS red,
       max(teamname) FILTER (WHERE side = 'Blue') AS blue_name,
       max(teamname) FILTER (WHERE side = 'Red')  AS red_name,
       max(result)   FILTER (WHERE side = 'Blue') AS blue_win,
       count(*) FILTER (WHERE side = 'Blue') AS n_blue,
       count(*) FILTER (WHERE side = 'Red')  AS n_red,
       sum(result) AS suma_result,
       count(*) FILTER (WHERE equipo IS NULL) AS sin_equipo
FROM t
GROUP BY gameid
ORDER BY date, gameid  -- orden fijo: sin él cambia en cada ejecución (y con él, el BT)
"""


def preparar_partidas(
    con: duckdb.DuckDBPyConnection, ligas: list[Liga]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Una fila por partida (azul vs rojo) de las ligas de la lista fija.

    Devuelve (válidas, excepciones). Se excluyen partidas sin exactamente un
    lado azul y uno rojo, sin equipo identificado, sin nº de partida o con un
    resultado que no suma 1 (errores de origen).
    """
    df = con.execute(PARTIDAS_SQL.format(filtro=filtro_sql(ligas))).df()
    motivo = pd.Series("", index=df.index)
    motivo[(df["n_blue"] != 1) | (df["n_red"] != 1)] += "lados;"
    motivo[df["sin_equipo"] > 0] += "sin_equipo;"
    motivo[df["game"].isna()] += "sin_game;"
    motivo[df["suma_result"] != 1] += "resultado;"
    motivo[df["blue"] == df["red"]] += "mismo_equipo;"
    df["motivo"] = motivo
    malas = df[motivo != ""]
    buenas = df[motivo == ""].drop(
        columns=["n_blue", "n_red", "suma_result", "sin_equipo", "motivo"]
    )
    buenas = buenas.astype({"blue_win": int, "game": int})
    return buenas, malas


# ----------------------------------------------------------------------------- config


def cargar_params(path: Path | None = None) -> ParamsElo:
    path = path or paths.CONFIG / "elo.toml"
    if not path.exists():
        return ParamsElo()
    cfg = tomllib.loads(path.read_text(encoding="utf-8")).get("elo", {})
    nombres = {f.name for f in fields(ParamsElo)}
    return ParamsElo(**{k: v for k, v in cfg.items() if k in nombres})


def guardar_config(
    params: ParamsElo, wr: pd.DataFrame, ventajas: dict[int, float], path: Path | None = None
) -> None:
    """Escribe config/elo.toml: parámetros (editables) + ventaja azul estimada."""
    path = path or paths.CONFIG / "elo.toml"
    total = wr["ganadas"].sum() / wr["partidas"].sum()
    lineas = [
        "# Parámetros del Elo. K y alpha se editan a mano (ajuste en la sesión 2).",
        "# La sección [ventaja_azul] la regenera `lolml elo` con los datos.",
        "",
        "[elo]",
        f"k = {params.k}",
        f"alpha = {params.alpha}  # regresión a la media en cada 1 de enero",
        f"media = {params.media}",
        f"ventaja_azul_inicial = {params.ventaja_azul_inicial}"
        "  # puntos para la 1ª temporada (sin previas)",
        "",
        "[ventaja_azul]",
        "# winrate del lado azul por temporada (año natural) en las ligas de la lista fija.",
        "# usada_pts = ventaja aplicada en esa temporada, estimada con las ANTERIORES.",
        f"global_winrate = {total:.4f}",
        f"global_pts = {winrate_a_puntos(total):.2f}  # para predecir partidas futuras",
        "",
        "[ventaja_azul.por_temporada]",
    ]
    for f in wr.itertuples():
        t = int(f.temporada)
        lineas.append(
            f'"{t}" = {{ partidas = {int(f.partidas)}, winrate = {f.winrate:.4f}, '
            f"pts = {winrate_a_puntos(f.winrate):.2f}, usada_pts = {ventajas[t]:.2f} }}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lineas) + "\n", encoding="utf-8")
