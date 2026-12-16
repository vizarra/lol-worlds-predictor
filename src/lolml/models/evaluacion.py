"""Evaluación del backtest frente a líneas base honestas.

Complementa `backtest.py` sin tocar `config/bt.toml` ni la tabla `predictions`:

- **Línea base "gana la región más fuerte"**: antes de cada torneo se ordenan los
  linajes por su winrate en partidas internacionales de los `anios` previos y se
  predice que gana el linaje mejor situado, con la probabilidad con la que esa regla
  acertó en esa misma ventana. Es la comparación honesta en internacionales: ganar a
  Elo o a la moneda es fácil cuando LCK y LPL ganan casi siempre.
- **Acierto por serie**: las partidas se agrupan en series (mismo torneo, mismo par
  de equipos, mismo día) y se predice como ganador de la serie al favorito medio.
- **Calibración**: probabilidad prevista del favorito frente a la frecuencia real,
  por tramos.

Sin fuga: todo lo que usa la línea base sale de partidas anteriores al inicio del
torneo, igual que el BT y el Elo congelados.
"""

import numpy as np
import pandas as pd

from lolml.models import backtest as B

PRIOR = 1.0  # suavizado de Laplace del winrate por linaje (victorias + 1) / (partidas + 2)


def ranking_linajes(previas: pd.DataFrame) -> dict[str, float]:
    """Winrate suavizado de cada linaje en partidas internacionales."""
    d = previas[previas["internacional"]]
    gana = pd.concat(
        [
            pd.DataFrame({"linaje": d["linaje_blue"], "v": d["blue_win"]}),
            pd.DataFrame({"linaje": d["linaje_red"], "v": 1 - d["blue_win"]}),
        ]
    )
    g = gana.groupby("linaje")["v"].agg(["sum", "count"])
    return ((g["sum"] + PRIOR) / (g["count"] + 2 * PRIOR)).to_dict()


def _signo_region(d: pd.DataFrame, rk: dict[str, float]) -> np.ndarray:
    """+1 si el linaje azul es el más fuerte, -1 si lo es el rojo, 0 si empatan."""
    rb = d["linaje_blue"].map(rk).fillna(0.5).to_numpy()
    rr = d["linaje_red"].map(rk).fillna(0.5).to_numpy()
    return np.sign(rb - rr)


def acierto_regla(previas: pd.DataFrame, rk: dict[str, float]) -> float:
    """Con qué frecuencia ganó el linaje más fuerte en las partidas previas (≥ 0,5)."""
    d = previas[previas["internacional"]]
    s = _signo_region(d, rk)
    hay = s != 0
    if not hay.any():
        return 0.5
    gana_fuerte = np.where(
        s[hay] > 0, d["blue_win"].to_numpy()[hay], 1 - d["blue_win"].to_numpy()[hay]
    )
    return float(max(0.5, gana_fuerte.mean()))


def walk_forward_region(partidas: pd.DataFrame, lista: list[B.Torneo], anios: int = 3):
    """Predicciones de la línea base "gana la región más fuerte" para cada torneo."""
    out = []
    for t in lista:
        desde = t.inicio - pd.DateOffset(years=anios)
        previas = partidas[(partidas["date"] < t.inicio) & (partidas["date"] >= desde)]
        rk = ranking_linajes(previas)
        q = acierto_regla(previas, rk)
        test = B.partidas_de(partidas, t)
        s = _signo_region(test, rk)
        p = np.where(s > 0, q, np.where(s < 0, 1 - q, 0.5))
        out.append(B._filas(t, test, p, "region", {"anios": anios}))
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------- series


def series(pred: pd.DataFrame) -> pd.DataFrame:
    """Una fila por (modelo, serie) con el favorito previsto y el ganador real.

    Serie = mismo torneo, mismo par de equipos y mismo día (UTC). Solo partidas
    internacionales. Las series empatadas (incompletas en los datos) se descartan.
    """
    d = pred[pred["internacional"]].copy()
    a = np.where(d["blue"] < d["red"], d["blue"], d["red"])
    b = np.where(d["blue"] < d["red"], d["red"], d["blue"])
    a_es_azul = d["blue"].to_numpy() == a
    d["a"], d["b"] = a, b
    d["dia"] = pd.to_datetime(d["date"]).dt.normalize()
    d["p_a"] = np.where(a_es_azul, d["p_blue"], 1 - d["p_blue"])
    d["gana_a"] = np.where(a_es_azul, d["blue_win"], 1 - d["blue_win"])
    g = (
        d.groupby(["modelo", "torneo", "a", "b", "dia"], sort=False)
        .agg(partidas=("gameid", "size"), p_a=("p_a", "mean"), victorias_a=("gana_a", "sum"))
        .reset_index()
    )
    g["victorias_b"] = g["partidas"] - g["victorias_a"]
    g = g[g["victorias_a"] != g["victorias_b"]].copy()
    g["gana_a"] = (g["victorias_a"] > g["victorias_b"]).astype(int)
    g["acierto"] = ((g["p_a"] > 0.5) == (g["gana_a"] == 1)).astype(int)
    return g


# ----------------------------------------------------------------------------- calibración


def calibracion(pred: pd.DataFrame, tramos: int = 5) -> pd.DataFrame:
    """Probabilidad media del favorito frente a su frecuencia real de victoria."""
    d = pred[pred["internacional"]]
    p = d["p_blue"].to_numpy()
    y = d["blue_win"].to_numpy()
    p_fav = np.maximum(p, 1 - p)
    gana_fav = np.where(p >= 0.5, y, 1 - y)
    bordes = np.linspace(0.5, 1.0, tramos + 1)
    idx = np.clip(np.digitize(p_fav, bordes[1:-1]), 0, tramos - 1)
    filas = []
    for i in range(tramos):
        m = idx == i
        if m.any():
            filas.append(
                {
                    "desde": bordes[i],
                    "hasta": bordes[i + 1],
                    "n": int(m.sum()),
                    "p_media": float(p_fav[m].mean()),
                    "frecuencia": float(gana_fav[m].mean()),
                }
            )
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------- resumen


def resumen(pred: pd.DataFrame) -> pd.DataFrame:
    """Métricas por bloque y modelo: por partida (internacionales) y por serie."""
    ser = series(pred)
    filas = []
    for (bloque, modelo), g in pred.groupby(["bloque", "modelo"]):
        s = ser[(ser["modelo"] == modelo) & ser["torneo"].isin(g["torneo"].unique())]
        filas.append(
            {
                "bloque": bloque,
                "modelo": modelo,
                **B.resumir(g),
                "series": len(s),
                "precision_series": float(s["acierto"].mean()) if len(s) else float("nan"),
            }
        )
    orden = {"bt": 0, "region": 1, "elo": 2, "50%": 3}
    return (
        pd.DataFrame(filas)
        .sort_values(["bloque", "modelo"], key=lambda c: c.map(orden) if c.name == "modelo" else c)
        .reset_index(drop=True)
    )


# ----------------------------------------------------------------------------- congelado


def predecir_congelado(
    partidas: pd.DataFrame,
    test: pd.DataFrame,
    torneo: B.Torneo,
    params_bt,
    params_elo,
    anios_region: int = 3,
) -> pd.DataFrame:
    """BT, región y Elo entrenados solo con partidas anteriores a `torneo.inicio`."""
    from lolml.models import bt as BT

    corte = torneo.inicio
    m = BT.ajustar(partidas, corte, params_bt)
    ratings, v = B.elo_congelado(partidas, corte, params_elo)
    previas = partidas[
        (partidas["date"] < corte) & (partidas["date"] >= corte - pd.DateOffset(years=anios_region))
    ]
    rk = ranking_linajes(previas)
    q = acierto_regla(previas, rk)
    s = _signo_region(test, rk)
    return pd.concat(
        [
            B._filas(torneo, test, m.predecir(test), "bt", params_bt.dict()),
            B._filas(torneo, test, np.where(s > 0, q, np.where(s < 0, 1 - q, 0.5)), "region", {}),
            B._filas(torneo, test, B.predecir_elo(test, ratings, v, params_elo.media), "elo", {}),
            B._filas(torneo, test, np.full(len(test), 0.5), "50%", {}),
        ],
        ignore_index=True,
    )
