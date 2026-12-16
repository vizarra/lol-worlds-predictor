"""Eventos internacionales reales y tasas por partida para la Crystal Ball.

OE etiqueta a veces con el código del torneo partidas que no son del evento
(clasificatorio LPL en «WLDs 2025», clasificatorios regionales de abril–junio en
«EWC 2026»). El evento es el último bloque de fechas sin huecos de más de
`hueco_dias` días (entre semifinales y final de Worlds hay 7) y debe contener
algún cruce entre linajes distintos.

P(alguna partida supera un umbral en un torneo de N partidas) con la tasa por
partida p de los internacionales: p ~ Beta(k + ½, n − k + ½) (Jeffreys) y
P = 1 − E[(1 − p)^N] = 1 − B(a, b + N) / B(a, b).
"""

import duckdb
import numpy as np
import pandas as pd
from scipy.special import betaln

LIGAS = ("WLDs", "MSI", "EWC", "FST")


def eventos(
    partidas: pd.DataFrame,
    corte: pd.Timestamp,
    anio_desde: int,
    ligas=LIGAS,
    hueco_dias: int = 10,
) -> pd.DataFrame:
    """Partidas de cada evento internacional (columna `evento`) anteriores al corte."""
    t = partidas[
        partidas["league"].isin(ligas)
        & (partidas["year"] >= anio_desde)
        & (partidas["date"] < corte)
    ]
    out = []
    for (liga, anio), d in t.groupby(["league", "year"]):
        fechas = np.sort(d["date"].dt.normalize().unique())
        saltos = np.flatnonzero(np.diff(fechas) > np.timedelta64(hueco_dias, "D"))
        inicio = fechas[saltos[-1] + 1] if len(saltos) else fechas[0]
        ev = d[d["date"] >= inicio]
        if ev["internacional"].any():
            out.append(ev.assign(evento=f"{liga} {anio}"))
    if not out:
        return t.iloc[:0].assign(evento="")
    return pd.concat(out, ignore_index=True)


def conteos(
    con: duckdb.DuckDBPyConnection, ev: pd.DataFrame, umbral_kills: int, umbral_cs: int
) -> pd.DataFrame:
    """Por evento: partidas, partidas con algún jugador ≥ umbral (kills, súbditos)."""
    con.register("ev_partidas", ev[["gameid"]])
    try:
        jug = con.execute(
            """
            SELECT gameid, max(kills) AS max_kills, max(minionkills) AS max_cs,
                   count(*) FILTER (WHERE kills >= ?) AS jug_kills,
                   count(*) FILTER (WHERE minionkills >= ?) AS jug_cs
            FROM oe_player
            WHERE position <> 'team' AND gameid IN (SELECT gameid FROM ev_partidas)
            GROUP BY gameid
            """,
            [umbral_kills, umbral_cs],
        ).df()
    finally:
        con.unregister("ev_partidas")
    d = ev[["gameid", "evento", "date"]].merge(jug, on="gameid", how="inner")
    g = d.groupby("evento").agg(
        inicio=("date", "min"),
        partidas=("gameid", "size"),
        partidas_kills=("max_kills", lambda s: int((s >= umbral_kills).sum())),
        partidas_cs=("max_cs", lambda s: int((s >= umbral_cs).sum())),
        jugadores_kills=("jug_kills", "sum"),
        jugadores_cs=("jug_cs", "sum"),
        max_kills=("max_kills", "max"),
        max_cs=("max_cs", "max"),
    )
    return g.sort_values("inicio").reset_index()


def p_alguna(k: int, n: int, partidas: np.ndarray) -> np.ndarray:
    """P(al menos una partida de `partidas` supera el umbral) con k de n reales."""
    a, b = k + 0.5, n - k + 0.5
    N = np.asarray(partidas, float)
    return 1.0 - np.exp(betaln(a, b + N) - betaln(a, b))


def poisson_worlds(
    tabla: pd.DataFrame,
    columna: str,
    anio: int,
    sd_previa: float = 1.0,
    n_muestras: int = 20_000,
    seed: int = 7,
) -> dict:
    """Regresión de Poisson por evento: y_e ~ Poisson(partidas_e · exp(β0 + βW·Worlds +
    γ_año)), con el año `anio` como referencia (γ = 0).

    Con 0 casos en Worlds la máxima verosimilitud de βW es −∞, así que hay previa
    N(0, sd_previa) para βW y los γ (β0 casi plana, N(log 0,02; 3)). Posterior por
    muestreo de importancia con una t de Student centrada en el MAP. Devuelve las
    muestras de la tasa por partida de Worlds en `anio` y un resumen de coeficientes.
    """
    from scipy.optimize import minimize
    from scipy.stats import multivariate_t

    anios = tabla["evento"].str.split().str[1].astype(int).to_numpy()
    worlds = tabla["evento"].str.startswith("WLDs").to_numpy(float)
    otros = sorted(int(a) for a in np.unique(anios) if a != anio)
    X = np.column_stack([np.ones(len(tabla)), worlds] + [(anios == a) * 1.0 for a in otros])
    y = tabla[columna].to_numpy(float)
    off = np.log(tabla["partidas"].to_numpy(float))
    media0 = np.r_[np.log(0.02), np.zeros(X.shape[1] - 1)]
    sd = np.r_[3.0, np.full(X.shape[1] - 1, sd_previa)]

    def logpost(b):
        eta = off + X @ b
        return float((y * eta - np.exp(eta)).sum() - 0.5 * (((b - media0) / sd) ** 2).sum())

    opt = minimize(lambda b: -logpost(b), media0, method="BFGS")
    prop = multivariate_t(loc=opt.x, shape=opt.hess_inv * 1.5, df=5, seed=seed)
    B = prop.rvs(n_muestras)
    lw = np.array([logpost(b) for b in B]) - prop.logpdf(B)
    w = np.exp(lw - lw.max())
    w /= w.sum()
    idx = np.random.default_rng(seed).choice(n_muestras, n_muestras, p=w)
    B = B[idx]
    tasa = np.exp(B[:, 0] + B[:, 1])  # Worlds en el año de referencia
    nombres = ["β0", "Worlds"] + [str(a) for a in otros]
    resumen = {
        n: (
            float(np.median(B[:, k])),
            float(np.quantile(B[:, k], 0.05)),
            float(np.quantile(B[:, k], 0.95)),
        )
        for k, n in enumerate(nombres)
    }
    return {"tasa": tasa, "coef": resumen, "ess": float(1 / (w**2).sum())}


def p_alguna_muestras(tasa: np.ndarray, partidas: np.ndarray, seed: int = 0) -> np.ndarray:
    """P(≥1 caso) en el torneo para cada muestra de la tasa, promediando sobre el nº de
    partidas de las simulaciones: 1 − E_N[exp(−tasa·N)]."""
    rng = np.random.default_rng(seed)
    N = rng.choice(np.asarray(partidas, float), size=min(len(partidas), 2000), replace=False)
    return 1.0 - np.exp(-np.outer(tasa, N)).mean(axis=1)


# ----------------------------------------------------------------------------- máximo de kills


def datos_max_kills(con: duckdb.DuckDBPyConnection, datos_duracion: pd.DataFrame) -> pd.DataFrame:
    """Partidas de eventos internacionales (con Δ walk-forward de `duracion.preparar`)
    y el máximo de kills de un jugador en cada una."""
    d = datos_duracion[datos_duracion["evento"] != ""][["gameid", "evento", "date", "dw"]]
    con.register("mk_partidas", d[["gameid"]])
    try:
        mk = con.execute(
            """
            SELECT gameid, max(kills) AS max_kills FROM oe_player
            WHERE position <> 'team' AND gameid IN (SELECT gameid FROM mk_partidas)
            GROUP BY gameid
            """
        ).df()
    finally:
        con.unregister("mk_partidas")
    return d.merge(mk, on="gameid")


def _diseno_max(d: pd.DataFrame, anio_ref: int, otros: list[int]) -> np.ndarray:
    anio = d["date"].dt.year.to_numpy()
    cols = [
        np.ones(len(d)),
        d["evento"].str.startswith("WLDs").to_numpy(float),
        d["dw"].to_numpy(float),
        d["dw"].to_numpy(float) ** 2,
    ]
    return np.column_stack(cols + [(anio == a) * 1.0 for a in otros])


def ajustar_max_kills(d: pd.DataFrame, anio_ref: int) -> dict:
    """Máximo de kills de un jugador por partida: binomial negativa desplazada,
    (máximo − c) ~ NB(μ, r) con log μ = β0 + βW·Worlds + βΔ·Δ + βΔ²·Δ² + γ_año
    (referencia `anio_ref`) y c ≤ mínimo observado elegido por verosimilitud.

    El máximo está infradisperso (internacionales 2023–2026: media 8,1, varianza 6,0):
    sin desplazar, la NB degenera en Poisson y ensancha la cola; una COM-Poisson
    ajusta el cuerpo pero se queda corta en la cola (≥15: 4,9 previstas frente a 13) y
    tiene peor verosimilitud (−1788 frente a −1771 con c = 3).
    """
    from scipy.optimize import minimize
    from scipy.special import gammaln

    otros = sorted(int(a) for a in d["date"].dt.year.unique() if a != anio_ref)
    X = _diseno_max(d, anio_ref, otros)
    y0 = d["max_kills"].to_numpy(float)
    mejor = None
    for c in range(int(y0.min()) + 1):
        y = y0 - c

        def nll(t, y=y):
            b, r = t[:-1], np.exp(t[-1])
            mu = np.exp(X @ b)
            return -float(
                (
                    gammaln(y + r)
                    - gammaln(r)
                    - gammaln(y + 1)
                    + r * np.log(r / (r + mu))
                    + y * np.log(mu / (r + mu))
                ).sum()
            )

        t0 = np.r_[np.log(y.mean()), np.zeros(X.shape[1] - 1), 1.0]
        opt = minimize(nll, t0, method="BFGS")
        if mejor is None or opt.fun < mejor[1].fun:
            mejor = (c, opt)
    c, opt = mejor
    nombres = ["β0", "Worlds", "Δ", "Δ²"] + [str(a) for a in otros]
    return {
        "coef": opt.x[:-1],
        "cov": opt.hess_inv[:-1, :-1],
        "r": float(np.exp(opt.x[-1])),
        "c": c,
        "logvero": -float(opt.fun),
        "nombres": nombres,
        "otros": otros,
        "anio_ref": anio_ref,
    }


def p_max_supera(modelo: dict, dw: np.ndarray, worlds: bool, umbral: int, coef=None) -> np.ndarray:
    """P(máximo de kills ≥ umbral) por partida, en el año de referencia. `coef` puede
    ser (k,) o una fila por partida (G, k)."""
    from scipy.stats import nbinom

    b = np.asarray(modelo["coef"] if coef is None else coef)
    dw = np.asarray(dw, float)
    b = np.broadcast_to(b, (len(dw), b.shape[-1]))
    mu = np.exp(b[:, 0] + (b[:, 1] if worlds else 0.0) + b[:, 2] * dw + b[:, 3] * dw**2)
    r = modelo["r"]
    return nbinom.sf(umbral - modelo["c"] - 1, r, r / (r + mu))
