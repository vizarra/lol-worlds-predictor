"""Backtest walk-forward sobre torneos internacionales.

Para cada torneo se entrena SOLO con partidas anteriores a su inicio y se
predicen todas sus partidas sin actualizar durante el torneo (como en el
Pick'Em). Las métricas se calculan sobre las partidas entre linajes distintos.
Los hiperparámetros se eligen con los torneos de AJUSTE (≤ 2022) y el resultado
honesto es el de los torneos de PRUEBA (2023–2025), que no se usan para elegir.
"""

import itertools
import json
from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from lolml.features import elo as E
from lolml.models import bt as BT

CODIGOS_INTERNACIONALES = ("WLDs", "MSI", "MSC", "FST", "EWC", "IEM", "IWCI")
ANIO_FIN_AJUSTE = 2022

REJILLA_BT = {
    "vida_media": [90.0, 180.0, 365.0, 730.0],
    "C": [0.03, 0.1, 0.3, 1.0, 3.0],
    "peso_internacional": [1.0, 3.0, 10.0, 30.0, 100.0],
}
REJILLA_ELO = {"k": [16.0, 24.0, 32.0, 48.0], "alpha": [0.1, 0.25, 0.5]}


@dataclass(frozen=True)
class Torneo:
    nombre: str  # p. ej. "WLDs 2023"
    league: str
    year: int
    inicio: pd.Timestamp


def torneos(partidas: pd.DataFrame, desde: int = 2017, hasta: int = 2025) -> list[Torneo]:
    t = partidas[partidas["league"].isin(CODIGOS_INTERNACIONALES)]
    t = t[(t["year"] >= desde) & (t["year"] <= hasta)]
    g = t.groupby(["league", "year"]).agg(inicio=("date", "min"), inter=("internacional", "sum"))
    g = g[g["inter"] > 0].reset_index().sort_values("inicio")
    return [Torneo(f"{r.league} {r.year}", r.league, int(r.year), r.inicio) for r in g.itertuples()]


def partidas_de(partidas: pd.DataFrame, t: Torneo) -> pd.DataFrame:
    return partidas[(partidas["league"] == t.league) & (partidas["year"] == t.year)]


# ----------------------------------------------------------------------------- Elo congelado


def elo_congelado(
    partidas: pd.DataFrame, corte: pd.Timestamp, params: E.ParamsElo
) -> tuple[dict[str, float], float]:
    """Ratings y ventaja azul tal como estaban justo antes de `corte`."""
    train = partidas[partidas["date"] < corte]
    res = E.calcular_elo(train, params)
    fin = E.ratings_finales(res, params)
    anio = corte.year
    regresa = fin["ultima_partida"].dt.year < anio
    fin.loc[regresa, "elo"] = params.media + (1 - params.alpha) * (
        fin.loc[regresa, "elo"] - params.media
    )
    previas = res[res["temporada"] < anio]
    v = (
        E.winrate_a_puntos(previas["blue_win"].mean())
        if len(previas)
        else params.ventaja_azul_inicial
    )
    return dict(zip(fin["equipo"], fin["elo"], strict=True)), v


def predecir_elo(test: pd.DataFrame, ratings: dict[str, float], v: float, media: float):
    rb = test["blue"].map(ratings).fillna(media).to_numpy()
    rr = test["red"].map(ratings).fillna(media).to_numpy()
    return 1.0 / (1.0 + 10.0 ** ((rr - rb - v) / 400.0))


# ----------------------------------------------------------------------------- métricas


def metricas(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return {
        "n": int(len(y)),
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "brier": float(np.mean((p - y) ** 2)),
        "precision": float(np.mean((p > 0.5) == (y == 1))),
    }


# ----------------------------------------------------------------------------- walk-forward


def _filas(t: Torneo, test: pd.DataFrame, p: np.ndarray, modelo: str, params: dict):
    return pd.DataFrame(
        {
            "modelo": modelo,
            "params": json.dumps(params, sort_keys=True),
            "torneo": t.nombre,
            "emitida": t.inicio,
            "gameid": test["gameid"].to_numpy(),
            "date": test["date"].to_numpy(),
            "blue": test["blue"].to_numpy(),
            "red": test["red"].to_numpy(),
            "internacional": test["internacional"].to_numpy(),
            "p_blue": p,
            "blue_win": test["blue_win"].to_numpy(),
        }
    )


def walk_forward_bt(partidas, lista: list[Torneo], params: BT.ParamsBT) -> pd.DataFrame:
    out = []
    for t in lista:
        test = partidas_de(partidas, t)
        m = BT.ajustar(partidas, t.inicio, params)
        out.append(_filas(t, test, m.predecir(test), "bt", params.dict()))
    return pd.concat(out, ignore_index=True)


def walk_forward_elo(partidas, lista: list[Torneo], params: E.ParamsElo) -> pd.DataFrame:
    out = []
    for t in lista:
        test = partidas_de(partidas, t)
        ratings, v = elo_congelado(partidas, t.inicio, params)
        p = predecir_elo(test, ratings, v, params.media)
        out.append(_filas(t, test, p, "elo", {"k": params.k, "alpha": params.alpha}))
    return pd.concat(out, ignore_index=True)


def walk_forward_50(partidas, lista: list[Torneo]) -> pd.DataFrame:
    out = []
    for t in lista:
        test = partidas_de(partidas, t)
        out.append(_filas(t, test, np.full(len(test), 0.5), "50%", {}))
    return pd.concat(out, ignore_index=True)


def resumir(pred: pd.DataFrame, solo_internacional: bool = True) -> dict[str, float]:
    d = pred[pred["internacional"]] if solo_internacional else pred
    return metricas(d["p_blue"].to_numpy(), d["blue_win"].to_numpy())


def buscar(partidas, ajuste: list[Torneo], n_jobs: int = -1):
    """Evalúa las rejillas de BT y Elo en los torneos de ajuste. Devuelve 2 tablas."""
    combos_bt = [BT.ParamsBT(*c) for c in itertools.product(*REJILLA_BT.values())]
    res_bt = Parallel(n_jobs=n_jobs)(
        delayed(walk_forward_bt)(partidas, ajuste, pr) for pr in combos_bt
    )
    tabla_bt = pd.DataFrame(
        [{**pr.dict(), **resumir(r)} for pr, r in zip(combos_bt, res_bt, strict=True)]
    ).sort_values("log_loss")
    combos_elo = [E.ParamsElo(k=k, alpha=a) for k, a in itertools.product(*REJILLA_ELO.values())]
    res_elo = Parallel(n_jobs=n_jobs)(
        delayed(walk_forward_elo)(partidas, ajuste, pr) for pr in combos_elo
    )
    tabla_elo = pd.DataFrame(
        [
            {"k": pr.k, "alpha": pr.alpha, **resumir(r)}
            for pr, r in zip(combos_elo, res_elo, strict=True)
        ]
    ).sort_values("log_loss")
    return tabla_bt, tabla_elo


def por_torneo(pred: pd.DataFrame) -> pd.DataFrame:
    d = pred[pred["internacional"]]
    filas = []
    for (modelo, torneo), g in d.groupby(["modelo", "torneo"], sort=False):
        m = metricas(g["p_blue"].to_numpy(), g["blue_win"].to_numpy())
        filas.append({"modelo": modelo, "torneo": torneo, **m})
    return pd.DataFrame(filas)


def guardar_predicciones(con: duckdb.DuckDBPyConnection, pred: pd.DataFrame, version: str):
    """Añade predicciones a la tabla `predictions` (reemplaza las de la misma versión)."""
    pred = pred.assign(version=version, creada=pd.Timestamp.now(tz="UTC").tz_localize(None))
    con.register("pred_df", pred)
    con.execute("CREATE TABLE IF NOT EXISTS predictions AS SELECT * FROM pred_df WHERE false")
    con.execute(
        "DELETE FROM predictions WHERE version = ? "
        "AND modelo IN (SELECT DISTINCT modelo FROM pred_df)",
        [version],
    )
    con.execute("INSERT INTO predictions BY NAME SELECT * FROM pred_df")
    con.unregister("pred_df")


# ----------------------------------------------------------------------------- datos


def cargar_partidas(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Partidas de la lista fija con linaje de cada equipo e indicador internacional."""
    from lolml.ligas import cargar_ligas
    from lolml.transform.regiones import asignar_linajes, linajes_por_temporada

    ligas = cargar_ligas()
    partidas, _ = E.preparar_partidas(con, ligas)
    return asignar_linajes(partidas, linajes_por_temporada(con, ligas))


def guardar_params_bt(params: BT.ParamsBT, elo: E.ParamsElo, path=None) -> None:
    from lolml import paths

    path = path or paths.CONFIG / "bt.toml"
    path.write_text(
        "# Hiperparámetros elegidos por `lolml backtest` (torneos de ajuste 2017–2022).\n\n"
        "[bt]\n"
        f"vida_media = {params.vida_media}  # días\n"
        f"C = {params.C}\n"
        f"peso_internacional = {params.peso_internacional}\n\n"
        "[elo_mejor]  # mejor Elo congelado de la misma rejilla, solo como referencia\n"
        f"k = {elo.k}\n"
        f"alpha = {elo.alpha}\n",
        encoding="utf-8",
    )


def cargar_params_bt(path=None) -> BT.ParamsBT:
    import tomllib

    from lolml import paths

    path = path or paths.CONFIG / "bt.toml"
    if not path.exists():
        return BT.ParamsBT()
    return BT.ParamsBT(**tomllib.loads(path.read_text(encoding="utf-8"))["bt"])
