"""Efecto de los cambios de parche en la presencia (picks + bans) de los campeones.

Para cada temporada (año natural) y parche p con partidas de primer nivel:
- base x = presencia ponderada en los parches anteriores de la temporada, con el
  mismo peso que el modelo de campeones (0,5^(distancia/vida media) hacia p);
- cambios = tipos recibidos en los parches desde el último jugado hasta p, ambos
  incluidos el segundo (si un parche no se jugó, sus cambios también cuentan);
- y = partidas en p con el campeón elegido o baneado, de n partidas.

Regresión binomial: logit π = a + b·logit x + Σ β_tipo·cambios
(+ efecto Worlds: desplazamiento y β_tipo aparte para las filas de Mundial, más
encogidos). La fila de un Mundial usa como base los datos de su temporada
anteriores al inicio, como el modelo de la Crystal Ball, y como objetivo la
presencia en el evento (partidas WLDs del parche del Mundial; sin clasificatorios).

Sin fuga: para el Mundial del año Y solo se entrena con filas cuyas partidas
objetivo son anteriores a su inicio y con los Mundiales anteriores.
"""

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from lolml.crystalball.campeones import peso_parche
from lolml.ligas import cargar_ligas, filtro_sql

TIPOS = ("buff", "nerf", "ajuste", "rework")
ROLES = ("top", "jng", "mid", "bot", "sup")
MIN_WORLDS = 40  # partidas del evento en su parche
K_ULT = 20.0  # partidas de la previa de la presencia en el último parche

SQL_PRESENCIA = """
WITH p AS (
  SELECT gameid, champion FROM oe_player
  WHERE {filtro} AND position IN ('top','jng','mid','bot','sup') AND champion IS NOT NULL
), b AS (
  SELECT gameid, x AS champion FROM oe_team, unnest([ban1, ban2, ban3, ban4, ban5]) AS t(x)
  WHERE {filtro} AND x IS NOT NULL
)
SELECT DISTINCT gameid, champion FROM (SELECT * FROM p UNION ALL SELECT * FROM b)
ORDER BY gameid, champion
"""
SQL_PARTIDAS = """
SELECT gameid, min(date) AS date, min(league) AS league, min(patch) AS patch
FROM oe_team WHERE {filtro} AND patch IS NOT NULL GROUP BY gameid ORDER BY date, gameid
"""
SQL_ROL = """
SELECT champion, mode(position) AS rol FROM oe_player
WHERE {filtro} AND position IN ('top','jng','mid','bot','sup') GROUP BY champion
ORDER BY champion
"""


def orden(parche: pd.Series | str) -> pd.Series | int:
    if isinstance(parche, str):
        a, b = parche.split(".")[:2]
        return int(a) * 100 + int(b)
    p = parche.astype(str).str.split(".", expand=True)
    return p[0].astype(int) * 100 + p[1].astype(int)


@dataclass
class Datos:
    partidas: pd.DataFrame  # gameid, date, league, patch, temporada, o
    presencia: pd.DataFrame  # gameid, champion
    rol: dict[str, str]
    worlds: pd.DataFrame  # temporada, patch, inicio, fin


def cargar(con: duckdb.DuckDBPyConnection) -> Datos:
    f = filtro_sql(cargar_ligas())
    partidas = con.execute(SQL_PARTIDAS.format(filtro=f)).df()
    partidas["temporada"] = partidas["date"].dt.year
    partidas["o"] = orden(partidas["patch"])
    pres = con.execute(SQL_PRESENCIA.format(filtro=f)).df()
    rol = dict(con.execute(SQL_ROL.format(filtro=f)).fetchall())
    # Mundial: parche con más partidas WLDs del año; evento = sus partidas WLDs
    w = partidas[partidas["league"] == "WLDs"]
    filas = []
    for t, d in w.groupby("temporada"):
        pw = d["patch"].value_counts().idxmax()
        ev = d[d["patch"] == pw]
        if len(ev) < MIN_WORLDS:  # solo clasificatorio (p. ej. LPL en «WLDs 2026», 16.17)
            continue
        filas.append(dict(temporada=t, patch=pw, inicio=ev["date"].min(), fin=ev["date"].max()))
    return Datos(partidas, pres, rol, pd.DataFrame(filas))


def _tasa(partidas: pd.DataFrame, presencia: pd.DataFrame, ref: str, vida: float) -> pd.Series:
    """Presencia ponderada por distancia de parche hacia `ref` (por campeón)."""
    w = pd.Series(peso_parche(partidas["patch"], ref, vida), index=partidas["gameid"].to_numpy())
    pr = presencia[presencia["gameid"].isin(w.index)]
    num = pr.assign(w=pr["gameid"].map(w)).groupby("champion")["w"].sum()
    return num / w.sum()


def cambios_hueco(cp: pd.DataFrame, desde_excl: int, hasta_incl: int) -> pd.DataFrame:
    """Por campeón: nº de parches de cada tipo entre dos parches (orden numérico)."""
    o = orden(cp["parche"])
    t = cp[(o > desde_excl) & (o <= hasta_incl)]
    out = pd.crosstab(t["campeon"], t["tipo"]).reindex(columns=list(TIPOS), fill_value=0)
    return out


def filas(
    d: Datos,
    cp: pd.DataFrame,
    vida: float = 3.0,
    min_partidas: int = 30,
    min_base: float = 50.0,
    piso: float = 0.002,
) -> pd.DataFrame:
    """Una fila por (temporada, parche objetivo, campeón) + filas de Mundial."""
    out = []
    worlds_ids = set()
    for _, w in d.worlds.iterrows():
        m = (d.partidas["league"] == "WLDs") & (d.partidas["patch"] == w["patch"])
        m &= d.partidas["temporada"] == w["temporada"]
        worlds_ids |= set(d.partidas.loc[m, "gameid"])
    for t, pt in d.partidas.groupby("temporada"):
        objetivo = pt[~pt["gameid"].isin(worlds_ids)]
        for p, g in objetivo.groupby("patch"):
            if len(g) < min_partidas:
                continue
            o = orden(p)
            antes = pt[(pt["o"] < o) & (pt["date"] < g["date"].min())]
            antes = antes[~antes["gameid"].isin(worlds_ids)]
            if len(antes) < min_base:
                continue
            out.append(
                _bloque(d, cp, antes, g, p, int(antes["o"].max()), vida, piso).assign(
                    temporada=t, patch=p, worlds=False, fin=g["date"].max()
                )
            )
        for _, w in d.worlds[d.worlds["temporada"] == t].iterrows():
            ev = pt[pt["gameid"].isin(worlds_ids)]
            antes = pt[pt["date"] < w["inicio"]]
            if len(antes) < min_base:
                continue
            out.append(
                _bloque(d, cp, antes, ev, w["patch"], int(antes["o"].max()), vida, piso).assign(
                    temporada=t, patch=w["patch"], worlds=True, fin=w["fin"]
                )
            )
    return pd.concat(out, ignore_index=True)


def base_y_cambios(
    d: Datos, cp: pd.DataFrame, antes: pd.DataFrame, ref: str, vida: float, piso: float
) -> pd.DataFrame:
    """Base x y cambios desde el último parche jugado hasta `ref` (campeones con x)."""
    x = _tasa(antes, d.presencia, ref, vida)
    df = pd.DataFrame({"x": x.clip(piso, 0.98)})
    df.index.name = "champion"
    ult = int(antes["o"].max())
    # tendencia: presencia en el último parche jugado, encogida hacia x (k partidas)
    g_ult = antes[antes["o"] == ult]
    y_ult = d.presencia[d.presencia["gameid"].isin(set(g_ult["gameid"]))]["champion"]
    y_ult = y_ult.value_counts().reindex(df.index, fill_value=0)
    df["x_ult"] = ((y_ult + K_ULT * df["x"]) / (len(g_ult) + K_ULT)).clip(piso, 0.98)
    c = cambios_hueco(cp, ult, orden(ref)).reindex(df.index, fill_value=0)
    df = df.join(c)
    df["rol"] = df.index.map(lambda k: d.rol.get(k, "mid"))
    return df


def _bloque(d, cp, antes, objetivo, ref, _ult, vida, piso) -> pd.DataFrame:
    df = base_y_cambios(d, cp, antes, ref, vida, piso)
    pr = d.presencia[d.presencia["gameid"].isin(set(objetivo["gameid"]))]
    df["y"] = pr["champion"].value_counts().reindex(df.index, fill_value=0)
    df["n"] = len(objetivo)
    return df.reset_index()


# ------------------------------------------------------------------------- modelo


@dataclass
class Spec:
    parche: bool = True  # efectos por tipo de cambio
    worlds: bool = True  # desplazamiento y efectos aparte en Mundiales
    rol: bool = False  # efecto de buff/nerf por rol
    tendencia: bool = True  # logit de la presencia en el último parche jugado
    l2: float = 1.0
    l2_worlds: float = 10.0


def diseno(df: pd.DataFrame, spec: Spec) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Matriz X (con intercepto y logit x) y penalización por columna."""
    cols = {"intercepto": np.ones(len(df)), "logit_x": logit(df["x"].to_numpy())}
    pen = {"intercepto": 0.0, "logit_x": 0.0}
    wv = df["worlds"].to_numpy().astype(float)
    if spec.tendencia:
        cols["logit_x_ult"] = logit(df["x_ult"].to_numpy())
        pen["logit_x_ult"] = 0.0
    if spec.worlds:
        cols["worlds"] = wv
        cols["worlds_logit_x"] = wv * cols["logit_x"]
        pen["worlds"] = pen["worlds_logit_x"] = spec.l2_worlds
    if spec.parche:
        for t in TIPOS:
            v = df[t].to_numpy().astype(float)
            cols[t] = v
            pen[t] = spec.l2
            if spec.worlds:
                cols[f"worlds_{t}"] = v * wv
                pen[f"worlds_{t}"] = spec.l2_worlds
        if spec.rol:
            for r in ROLES:
                es = (df["rol"] == r).to_numpy().astype(float)
                for t in ("buff", "nerf"):
                    cols[f"{t}_{r}"] = df[t].to_numpy() * es
                    pen[f"{t}_{r}"] = spec.l2 * 3
    nombres = list(cols)
    return np.column_stack([cols[k] for k in nombres]), np.array([pen[k] for k in nombres]), nombres


@dataclass
class Ajuste:
    spec: Spec
    coef: np.ndarray
    nombres: list[str]

    def predecir(self, df: pd.DataFrame) -> np.ndarray:
        X, _, _ = diseno(df, self.spec)
        return expit(X @ self.coef)

    def tabla(self) -> dict[str, float]:
        return {k: round(float(v), 4) for k, v in zip(self.nombres, self.coef, strict=True)}


def ajustar(df: pd.DataFrame, spec: Spec) -> Ajuste:
    X, pen, nombres = diseno(df, spec)
    y, n = df["y"].to_numpy(float), df["n"].to_numpy(float)
    escala = n.sum()

    def f(b):
        eta = X @ b
        mu = expit(eta)
        ll = y * eta - n * np.logaddexp(0, eta)
        g = X.T @ (y - n * mu)
        return (-ll.sum() + 0.5 * (pen * b * b).sum() * escala / 1e4) / escala, (
            -g + pen * b * escala / 1e4
        ) / escala

    b0 = np.zeros(X.shape[1])
    b0[1] = 1.0
    r = minimize(f, b0, jac=True, method="L-BFGS-B")
    return Ajuste(spec, r.x, nombres)


def log_loss_binom(y: np.ndarray, n: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (n - y) * np.log1p(-p)).sum() / n.sum())


# ----------------------------------------------------------------------- backtest

PUNTOS = (50, 20, 10)


def _puntos_reales(eleccion: str, real: pd.Series) -> int:
    """Puntos de la elección según el puesto real (empates: el mejor puesto)."""
    v = real.get(eleccion, 0)
    puesto = int((real > v).sum())
    return PUNTOS[puesto] if puesto < len(PUNTOS) else 0


def simular_presencia(
    modelo,
    est,
    factor: dict[str, float],
    n_rep: int,
    seed: int,
    fearless: bool,
    tau: float = 1.2,
    tau_bo1: float = 2.2,
) -> tuple[np.ndarray, np.ndarray]:
    """(n_rep, C) presencias simuladas sobre la estructura real, con las tasas del
    modelo multiplicadas por `factor` (campeón → π/x)."""
    from dataclasses import replace

    from lolml.crystalball import campeones as Ch

    f = np.array([factor.get(c, 1.0) for c in modelo.campeones])
    m = replace(
        modelo,
        tasa_pick=np.clip(modelo.tasa_pick * f, 1e-6, 1),
        tasa_ban=np.clip(modelo.tasa_ban * f, 1e-6, 1),
    )
    G, C = len(est.serie), len(m.campeones)
    s = np.concatenate([est.serie + r * (est.serie.max() + 1) for r in range(n_rep)])
    n = np.tile(est.n_en_serie, n_rep)
    t = np.tile(np.where(Ch.es_bo1(est.serie), tau_bo1, tau), n_rep)
    rng = np.random.default_rng(seed)
    dr = Ch.simular_draft(m, s, n, np.full(len(s), 32.0), rng, fearless, t)
    rep = np.repeat(np.arange(n_rep), G)
    pres = np.zeros((n_rep, C))
    for arr in (dr.picks, dr.bans):
        np.add.at(pres, (np.repeat(rep, 10), arr.ravel()), 1)
    return pres / G, np.array(m.campeones)


def backtest_worlds(
    con: duckdb.DuckDBPyConnection,
    d: Datos,
    df: pd.DataFrame,
    specs: dict[str, Spec],
    params_campeones,
    n_rep: int = 200,
    seed: int = 7,
    anios=range(2016, 2026),
) -> tuple[pd.DataFrame, dict]:
    """Por Mundial y brazo: log loss, MAE de presencia, acierto del más presente y
    puntos de la P14 (elección por puntos esperados sobre las series reales)."""
    from lolml.crystalball import campeones as Ch
    from lolml.crystalball.preguntas import ranking

    res, coefs = [], {}
    for anio in anios:
        w = d.worlds[d.worlds["temporada"] == anio]
        if w.empty:
            continue
        w = w.iloc[0]
        ent = df[
            (~df["worlds"] & (df["fin"] < w["inicio"])) | (df["worlds"] & (df["temporada"] < anio))
        ]
        prueba = df[df["worlds"] & (df["temporada"] == anio)].reset_index(drop=True)
        picks, bans = Ch.cargar(con, w["inicio"])
        modelo = Ch.ajustar(picks, bans, w["patch"], params_campeones)
        est = Ch.estructura_real(
            con, "WLDs", str(w["inicio"].date()), str((w["fin"] + pd.Timedelta(days=1)).date())
        )
        # presencia real del evento con todos los campeones (también los sin base)
        ids = d.partidas[
            (d.partidas["league"] == "WLDs")
            & (d.partidas["patch"] == w["patch"])
            & (d.partidas["temporada"] == anio)
        ]["gameid"]
        pr = d.presencia[d.presencia["gameid"].isin(set(ids))]
        real_todo = pr["champion"].value_counts() / len(ids)
        brazos = {"produccion": prueba["x"].to_numpy()}
        for nombre, spec in specs.items():
            a = ajustar(ent, spec)
            coefs[(anio, nombre)] = a.tabla()
            brazos[nombre] = a.predecir(prueba)
        for nombre, pi in brazos.items():
            factor = dict(zip(prueba["champion"], pi / prueba["x"].to_numpy(), strict=True))
            pres, camp = simular_presencia(modelo, est, factor, n_rep, seed, fearless=anio >= 2025)
            r = ranking(14, "", pres, list(camp), np.random.default_rng(seed))
            eleccion, ep = r.opciones[0]
            media = pd.Series(pres.mean(axis=0), index=camp)
            comun = real_todo.index.union(media.index)
            err = (
                media.reindex(comun, fill_value=0) - real_todo.reindex(comun, fill_value=0)
            ).abs()
            top20 = real_todo.index[:20]
            res.append(
                dict(
                    anio=anio,
                    brazo=nombre,
                    log_loss=log_loss_binom(prueba["y"].to_numpy(), prueba["n"].to_numpy(), pi),
                    mae=float(err.mean()),
                    mae_top20=float(err.reindex(top20).mean()),
                    top_previsto=media.idxmax(),
                    top_real=real_todo.index[0],
                    acierta_top=media.idxmax() == real_todo.index[0],
                    eleccion_p14=eleccion,
                    ep_p14=round(ep, 1),
                    puntos_p14=_puntos_reales(eleccion, real_todo),
                )
            )
    return pd.DataFrame(res), coefs


def factor_parche(
    con: duckdb.DuckDBPyConnection,
    cp: pd.DataFrame,
    corte: pd.Timestamp,
    parche: str,
    spec: Spec,
    vida: float = 3.0,
) -> tuple[dict[str, float], pd.DataFrame, Ajuste]:
    """π/x por campeón para un Mundial que empieza en `corte` con el parche dado:
    se entrena con las filas anteriores al corte y los Mundiales anteriores."""
    d = cargar(con)
    df = filas(d, cp, vida=vida)
    ent = df[
        (~df["worlds"] & (df["fin"] < corte)) | (df["worlds"] & (df["temporada"] < corte.year))
    ]
    a = ajustar(ent, spec)
    pt = d.partidas[(d.partidas["temporada"] == corte.year) & (d.partidas["date"] < corte)]
    fila = base_y_cambios(d, cp, pt, parche, vida, 0.002).reset_index().assign(worlds=True)
    fila["pi"] = a.predecir(fila)
    fila["factor"] = fila["pi"] / fila["x"]
    return dict(zip(fila["champion"], fila["factor"], strict=True)), fila, a
