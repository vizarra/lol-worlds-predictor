"""Campeones: picks y bans por partida con Fearless dentro de la serie.

Datos: picks y bans de la temporada (año natural del corte) en la lista fija de
ligas, anteriores al corte. Cada partida pesa 0,5^(distancia de parche / vida
media), con la distancia medida hacia el parche del torneo. En 2025–2026 todo el
primer nivel ya jugaba Fearless (0 campeones repetidos por serie), así que no hay
peso aparte para Fearless.

En cada partida simulada:
- bans: 10 campeones sin repetición, con pesos tasa_ban^τ;
- picks: 10 de los restantes, con pesos tasa_pick^τ;
- Fearless: un campeón elegido en una partida no se puede elegir ni banear en
  las siguientes de la misma serie;
- bando ganador: 5 de los 10 picks, con pesos según el winrate encogido;
- muertes de cada pick ~ Poisson(muertes/minuto del campeón según resultado × d).
La concentración τ va aparte para las Bo1 (τ_bo1) y para las partidas de series
(τ), calibradas con los campeones distintos de los internacionales Fearless reales
con su estructura de series.
"""

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from lolml.ligas import cargar_ligas, filtro_sql

SQL_PICKS = """
SELECT gameid, date, patch, champion, result, deaths, gamelength / 60.0 AS minutos
FROM oe_player
WHERE {filtro} AND date >= '{anio}-01-01' AND date < '{corte}'
  AND position IN ('top', 'jng', 'mid', 'bot', 'sup') AND champion IS NOT NULL
ORDER BY date, gameid, participantid  -- orden fijo: DuckDB no lo garantiza sin ORDER BY
"""
SQL_BANS = """
SELECT gameid, date, patch, b AS champion
FROM oe_team, unnest([ban1, ban2, ban3, ban4, ban5]) AS t(b)
WHERE {filtro} AND date >= '{anio}-01-01' AND date < '{corte}' AND b IS NOT NULL
ORDER BY date, gameid, side, champion
"""


@dataclass
class ParamsCampeones:
    vida_media_parches: float = 3.0
    prior_winrate: float = 10.0  # partidas a 50 %
    prior_minutos: float = 300.0  # muertes/minuto hacia la media
    tau: float = 1.0


@dataclass
class ModeloCampeones:
    campeones: list[str]
    tasa_pick: np.ndarray  # (C,) P(pick en una partida)
    tasa_ban: np.ndarray
    winrate: np.ndarray
    muertes_pm: np.ndarray  # (C, 2) [derrota, victoria]
    tau: float  # concentración en partidas dentro de series (Bo3/Bo5)
    tau_bo1: float | None = None  # concentración en Bo1 (None = la misma)

    @property
    def indice(self) -> dict[str, int]:
        return {c: i for i, c in enumerate(self.campeones)}


def _menor(parche: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    partes = parche.astype(str).str.split(".", n=2, expand=True)
    return partes[0].astype(float).to_numpy(), partes[1].astype(float).to_numpy()


def peso_parche(parche: pd.Series, referencia: str, vida_media: float) -> np.ndarray:
    mayor, menor = _menor(parche)
    rmay, rmen = (float(x) for x in referencia.split(".")[:2])
    dist = np.where(mayor == rmay, np.abs(rmen - menor), 24 * np.abs(rmay - mayor) + menor)
    return 0.5 ** (dist / vida_media)


def cargar(
    con: duckdb.DuckDBPyConnection, corte: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fmt = dict(filtro=filtro_sql(cargar_ligas()), anio=corte.year, corte=corte)
    picks = con.execute(SQL_PICKS.format(**fmt)).df().dropna(subset=["patch"])
    bans = con.execute(SQL_BANS.format(**fmt)).df().dropna(subset=["patch"])
    return picks, bans


def ajustar(
    picks: pd.DataFrame, bans: pd.DataFrame, parche: str, params: ParamsCampeones
) -> ModeloCampeones:
    picks = picks.assign(w=peso_parche(picks["patch"], parche, params.vida_media_parches))
    bans = bans.assign(w=peso_parche(bans["patch"], parche, params.vida_media_parches))
    juegos = picks.drop_duplicates("gameid")["w"].sum()
    campeones = sorted(set(picks["champion"]) | set(bans["champion"]))
    C = len(campeones)
    ix = {c: i for i, c in enumerate(campeones)}
    pc = picks["champion"].map(ix).to_numpy()
    bc = bans["champion"].map(ix).to_numpy()
    w = picks["w"].to_numpy()
    n_pick = np.bincount(pc, weights=w, minlength=C)
    n_ban = np.bincount(bc, weights=bans["w"].to_numpy(), minlength=C)
    gana = np.bincount(pc, weights=w * picks["result"].to_numpy(), minlength=C)
    k = params.prior_winrate
    muertes = np.zeros((C, 2))
    for r in (0, 1):
        m = picks["result"].to_numpy() == r
        d = np.bincount(pc[m], weights=(w * picks["deaths"].to_numpy())[m], minlength=C)
        mins = np.bincount(pc[m], weights=(w * picks["minutos"].to_numpy())[m], minlength=C)
        mu = d.sum() / mins.sum()
        muertes[:, r] = (d + params.prior_minutos * mu) / (mins + params.prior_minutos)
    return ModeloCampeones(
        campeones=campeones,
        tasa_pick=np.clip(n_pick / juegos, 1e-6, 1),
        tasa_ban=np.clip(n_ban / juegos, 1e-6, 1),
        winrate=np.divide(gana + k * 0.5, n_pick + k, out=np.full(C, 0.5), where=n_pick + k > 0),
        muertes_pm=muertes,
        tau=params.tau,
    )


@dataclass
class DraftPartidas:
    """(G, 10) por partida: picks (5 del ganador primero), bans y muertes de cada pick."""

    picks: np.ndarray
    bans: np.ndarray
    muertes: np.ndarray


def _top_k(claves: np.ndarray, k: int) -> np.ndarray:
    return np.argpartition(-claves, k - 1, axis=1)[:, :k]


def simular_draft(
    modelo: ModeloCampeones,
    serie: np.ndarray,
    n_en_serie: np.ndarray,
    minutos: np.ndarray,
    rng: np.random.Generator,
    fearless: bool = True,
    tau: float | np.ndarray | None = None,
) -> DraftPartidas:
    """Draft de cada partida. `serie` agrupa las partidas de una misma serie.
    `tau`: escalar o uno por partida (por defecto, el del modelo)."""
    tau = modelo.tau if tau is None else tau
    G, C = len(serie), len(modelo.campeones)
    tau_g = np.broadcast_to(np.asarray(tau, float), (G,))
    series, local = np.unique(serie, return_inverse=True)
    usados = np.zeros((len(series), C), dtype=bool)
    lp, lb = np.log(modelo.tasa_pick), np.log(modelo.tasa_ban)
    lw = np.log(modelo.winrate / (1 - modelo.winrate))
    picks = np.empty((G, 10), dtype=np.int16)
    bans = np.empty((G, 10), dtype=np.int16)
    for pos in range(int(n_en_serie.max()) + 1 if G else 0):
        g = np.flatnonzero(n_en_serie == pos)
        if not len(g):
            continue
        prohibido = usados[local[g]] if fearless else np.zeros((len(g), C), dtype=bool)
        kb = tau_g[g, None] * lb + rng.gumbel(size=(len(g), C))
        kb[prohibido] = -np.inf
        b = _top_k(kb, 10)
        kp = tau_g[g, None] * lp + rng.gumbel(size=(len(g), C))
        kp[prohibido] = -np.inf
        kp[np.arange(len(g))[:, None], b] = -np.inf
        p = _top_k(kp, 10)
        # 5 del ganador: Gumbel-top-5 sobre el log-odds del winrate
        kw = lw[p] + rng.gumbel(size=p.shape)
        orden = np.argsort(-kw, axis=1)
        p = np.take_along_axis(p, orden, axis=1)
        picks[g], bans[g] = p, b
        usados[local[g][:, None], p] = True
    res = np.broadcast_to(np.repeat([1, 0], 5)[None, :], picks.shape)
    lam = modelo.muertes_pm[picks, res] * minutos[:, None]
    return DraftPartidas(picks, bans, rng.poisson(lam))


# ----------------------------------------------------------------------------- calibración


@dataclass
class Estructura:
    """Series reales de un torneo y lo que se calibra con ellas."""

    serie: np.ndarray  # (G,) serie de cada partida
    n_en_serie: np.ndarray  # (G,) 0, 1, … dentro de la serie
    partidas: int
    distintos: int  # campeones distintos elegidos
    series_con_repeticion: int  # 0 = Fearless


def estructura_real(
    con: duckdb.DuckDBPyConnection, liga: str, desde: str, hasta: str
) -> Estructura:
    """Series de un torneo real: mismo par de equipos en partidas seguidas (≤ 8 h)."""
    t = con.execute(
        """
        SELECT gameid, min(date) AS date, string_agg(teamname, '|' ORDER BY teamname) AS par
        FROM oe_team WHERE league = ? AND date >= ? AND date < ? GROUP BY gameid
        ORDER BY date
        """,
        [liga, desde, hasta],
    ).df()
    serie, n_en, actual, prev_par, prev_fecha = [], [], -1, None, None
    for par, fecha in zip(t["par"], t["date"], strict=True):
        nueva = par != prev_par or (fecha - prev_fecha) > pd.Timedelta(hours=8)
        if nueva:
            actual += 1
            k = 0
        serie.append(actual)
        n_en.append(k)
        k += 1
        prev_par, prev_fecha = par, fecha
    picks = con.execute(
        """
        SELECT gameid, champion FROM oe_player
        WHERE league = ? AND date >= ? AND date < ? AND position <> 'team'
        """,
        [liga, desde, hasta],
    ).df()
    picks["serie"] = picks["gameid"].map(dict(zip(t["gameid"], serie, strict=True)))
    veces = picks.groupby(["serie", "champion"])["gameid"].nunique()
    repetidas = veces[veces > 1].index.get_level_values("serie").nunique()
    return Estructura(
        serie=np.array(serie),
        n_en_serie=np.array(n_en),
        partidas=len(t),
        distintos=int(picks["champion"].nunique()),
        series_con_repeticion=int(repetidas),
    )


def es_bo1(serie: np.ndarray) -> np.ndarray:
    """Partidas de series de una sola partida (en torneos reales, las Bo1)."""
    _, inv, cuenta = np.unique(serie, return_inverse=True, return_counts=True)
    return cuenta[inv] == 1


def distintos_simulados(
    modelo: ModeloCampeones,
    serie: np.ndarray,
    n_en_serie: np.ndarray,
    tau: float,
    n_rep: int,
    rng: np.random.Generator,
    tau_bo1: float | None = None,
    fearless: bool = True,
) -> np.ndarray:
    """Campeones distintos elegidos en `n_rep` repeticiones de la estructura dada."""
    G = len(serie)
    s = np.concatenate([serie + r * (serie.max() + 1) for r in range(n_rep)])
    n = np.tile(n_en_serie, n_rep)
    t = np.where(es_bo1(serie), tau if tau_bo1 is None else tau_bo1, tau)
    d = simular_draft(modelo, s, n, np.full(len(s), 32.0), rng, fearless, np.tile(t, n_rep))
    picks = d.picks.reshape(n_rep, G * 10)
    return np.array([len(np.unique(fila)) for fila in picks])


@dataclass
class Calibracion:
    tau: float  # partidas dentro de series (Bo3/Bo5)
    tau_bo1: float
    simulados: np.ndarray  # (R, len(rejilla_bo1), len(rejilla_serie)) media de distintos
    reales: np.ndarray  # (R,)
    loo: np.ndarray  # (R,) previsión de cada referencia calibrando con las demás
    en_optimo: np.ndarray  # (R,) simulados con (τ, τ_bo1) elegidos
    sd_interna: np.ndarray  # (R,) desviación típica de las repeticiones en el óptimo

    @property
    def sesgo(self) -> float:
        """Media de (previsto − real) dejando uno fuera."""
        return float(np.nanmean(self.loo - self.reales))

    @property
    def sigma_modelo(self) -> float:
        """Error de calibración por torneo, sin el azar propio de cada torneo:
        √(media((previsto − real)² dejando uno fuera) − media(var interna))."""
        e2 = np.nanmean((self.loo - self.reales) ** 2)
        return float(np.sqrt(max(e2 - np.mean(self.sd_interna**2), 0.0)))


def _optimo(T: np.ndarray, reales: np.ndarray, idx: list[int]) -> tuple[int, int]:
    err = (((T[idx] - reales[idx, None, None]) / reales[idx, None, None]) ** 2).mean(axis=0)
    i, j = np.unravel_index(int(err.argmin()), err.shape)
    return int(i), int(j)


def calibrar_tau(
    referencias: list[tuple[ModeloCampeones, Estructura]],
    rejilla_serie: np.ndarray,
    rejilla_bo1: np.ndarray,
    n_rep: int = 60,
    seed: int = 7,
) -> Calibracion:
    """(τ, τ_bo1) que minimizan el error relativo cuadrático medio de los campeones
    distintos en las referencias (modelo al corte de cada torneo y su estructura real).

    Un solo τ sobreestimaba la variedad en los formatos con muchas Bo1 (en una
    partida suelta los equipos van a lo seguro): calibrado solo con el MSI 2025
    daba 105 campeones para Worlds 2025 (real 95). Con dos τ el error dejando uno
    fuera baja de 7,8 a 4,0 campeones.
    """
    R = len(referencias)
    T = np.zeros((R, len(rejilla_bo1), len(rejilla_serie)))
    hay_bo1 = np.zeros(R, dtype=bool)
    for e, (m, est) in enumerate(referencias):
        hay_bo1[e] = es_bo1(est.serie).any()
        for i, tb in enumerate(rejilla_bo1):
            for j, ts in enumerate(rejilla_serie):
                if not hay_bo1[e] and i > 0:  # sin Bo1, τ_bo1 no influye
                    T[e, i, j] = T[e, 0, j]
                    continue
                T[e, i, j] = distintos_simulados(
                    m,
                    est.serie,
                    est.n_en_serie,
                    float(ts),
                    n_rep,
                    np.random.default_rng(seed),
                    tau_bo1=float(tb),
                ).mean()
    reales = np.array([est.distintos for _, est in referencias], dtype=float)
    i, j = _optimo(T, reales, list(range(R)))
    loo = (
        np.array([T[e][_optimo(T, reales, [k for k in range(R) if k != e])] for e in range(R)])
        if R > 1
        else np.full(R, np.nan)
    )
    tau = float(rejilla_serie[j])
    tau_bo1 = float(rejilla_bo1[i]) if hay_bo1.any() else tau
    sd = np.array(
        [
            distintos_simulados(
                m,
                est.serie,
                est.n_en_serie,
                tau,
                4 * n_rep,
                np.random.default_rng(seed + 1),
                tau_bo1=tau_bo1,
            ).std()
            for m, est in referencias
        ]
    )
    return Calibracion(tau, tau_bo1, T, reales, loo, T[:, i, j], sd)
