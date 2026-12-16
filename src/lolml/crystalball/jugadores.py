"""Estadísticas por partida de jugadores: plantillas, tasas encogidas y muestreo.

Datos: partidas de la temporada (año natural del corte) en la lista fija de
ligas, anteriores al corte (sin fuga). La duración de las partidas simuladas sale
de `duracion.py` (diferencia de fuerza del BT). Peso de cada partida 0,5^(edad/vida_media).

Tasas por jugador y resultado (victoria/derrota), encogidas hacia la media de su
rol con una previa de `prior_*` unidades (pocos datos = más cerca de la media):
- kills por «minuto efectivo» d₀·(d/d₀)^γ: en 2026 el ganador mata 0,17/min en
  partidas de ≤25 min y 0,09/min en las de >45 (γ < 1), y el perdedor al revés;
  γ por resultado se estima por máxima verosimilitud (Poisson);
- súbditos por minuto efectivo (con su propio γ) y daño por minuto;
- cuota de las muertes de su equipo;
- asistencias sobre las kills del equipo que no son suyas.

En cada partida simulada (duración d):
- kills ~ Poisson(tasa·d₀·(d/d₀)^γ·G), G ~ Gamma(r, 1/r) con r por rol;
- las muertes de un equipo son las kills del rival repartidas por cuota;
- asistencias ~ Binomial(kills del equipo − propias, ratio): participación ≤ 1;
- súbditos = tasa·d₀·(d/d₀)^γ_cs·lognormal(σ), daño = tasa·d·lognormal(σ).
"""

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from lolml.ligas import cargar_ligas, filtro_sql

ROLES = ("top", "jng", "mid", "bot", "sup")
RES = (0, 1)  # derrota, victoria
D0 = 32.0  # minutos de referencia de los minutos efectivos
REJILLA_GAMMA = np.round(np.arange(0.0, 2.01, 0.05), 2)

SQL_JUGADORES = """
SELECT gameid, date, league, coalesce(teamid, teamname) AS equipo, teamname,
       playername AS jugador, position AS rol, result, kills, deaths, assists,
       teamkills, teamdeaths, damagetochampions AS dano, minionkills AS cs,
       gamelength / 60.0 AS minutos
FROM oe_player
WHERE {filtro} AND date >= '{anio}-01-01' AND date < '{corte}' AND position IN
      ('top', 'jng', 'mid', 'bot', 'sup') AND playername IS NOT NULL
ORDER BY date, gameid, participantid  -- orden fijo: DuckDB no lo garantiza sin ORDER BY
"""


@dataclass
class ParamsJugadores:
    vida_media_dias: float = 90.0
    prior_minutos: float = 300.0  # ≈ 10 partidas a la media del rol
    prior_muertes: float = 30.0  # muertes del equipo
    prior_asistencias: float = 60.0  # kills del equipo ajenas


@dataclass
class ModeloJugadores:
    jugadores: list[str]  # nombre de cada índice
    rol: np.ndarray  # (J,) índice en ROLES
    kpm: np.ndarray  # (J, 2) kills/minuto [derrota, victoria]
    cuota_muertes: np.ndarray  # (J, 2)
    ratio_asist: np.ndarray  # (J, 2)
    dpm: np.ndarray  # (J, 2) daño/minuto
    cspm: np.ndarray  # (J, 2) súbditos/minuto
    gamma_kills: np.ndarray  # (2,) exponente de la duración [derrota, victoria]
    gamma_cs: np.ndarray  # (2,)
    r_kills: np.ndarray  # (5,) dispersión por rol
    sigma_dano: np.ndarray  # (5,)
    sigma_cs: np.ndarray  # (5,)
    partidas: np.ndarray  # (J,) partidas en los datos (sin peso)

    @property
    def indice(self) -> dict[str, int]:
        return {j: i for i, j in enumerate(self.jugadores)}


def cargar_partidas_jugadores(con: duckdb.DuckDBPyConnection, corte: pd.Timestamp) -> pd.DataFrame:
    sql = SQL_JUGADORES.format(filtro=filtro_sql(cargar_ligas()), anio=corte.year, corte=corte)
    df = con.execute(sql).df()
    return df.dropna(subset=["kills", "deaths", "assists", "dano", "cs", "minutos"])


def pesos_recencia(fechas: pd.Series, corte: pd.Timestamp, vida_media: float) -> np.ndarray:
    edad = (corte - pd.to_datetime(fechas)).dt.total_seconds().to_numpy() / 86400
    return 0.5 ** (np.maximum(edad, 0) / vida_media)


def _encoger(num, den, num_rol, den_rol, prior):
    """(num + prior·μ_rol) / (den + prior), con μ_rol = num_rol / den_rol."""
    mu = num_rol / den_rol
    return (num + prior * mu) / (den + prior)


REJILLA_R = np.geomspace(1.0, 1000.0, 61)


def _dispersion_nb(x: np.ndarray, mu: np.ndarray) -> float:
    """r de la binomial negativa (media μ conocida) por máxima verosimilitud en rejilla.

    El método de momentos daba colas demasiado gordas (≥15 kills: 3,0 % simulado
    frente a 1,9 % real en 2026)."""
    from scipy.stats import nbinom

    mu = np.maximum(mu, 1e-6)
    ll = [nbinom.logpmf(x, r, r / (r + mu)).sum() for r in REJILLA_R]
    return float(REJILLA_R[int(np.argmax(ll))])


def efectivos(minutos, gamma):
    return D0 * (np.asarray(minutos, float) / D0) ** gamma


def _gamma(kills: np.ndarray, minutos: np.ndarray, jugador: np.ndarray) -> float:
    """γ que maximiza la verosimilitud Poisson con una tasa propia por jugador."""
    mejor, ll_mejor = 1.0, -np.inf
    J = int(jugador.max()) + 1
    for g in REJILLA_GAMMA:
        e = efectivos(minutos, g)
        tasa = np.bincount(jugador, kills, J) / np.maximum(np.bincount(jugador, e, J), 1e-9)
        mu = np.maximum(tasa[jugador] * e, 1e-9)
        ll = float((kills * np.log(mu) - mu).sum())
        if ll > ll_mejor:
            mejor, ll_mejor = float(g), ll
    return mejor


def _sigma_robusta(z: np.ndarray) -> float:
    """σ por la mediana de desviaciones absolutas (poco sensible a partidas raras)."""
    return float(1.4826 * np.median(np.abs(z - np.median(z))))


def ajustar(df: pd.DataFrame, corte: pd.Timestamp, params: ParamsJugadores) -> ModeloJugadores:
    df = df.assign(
        w=pesos_recencia(df["date"], corte, params.vida_media_dias),
        rol_i=df["rol"].map({r: i for i, r in enumerate(ROLES)}),
        ajenas=(df["teamkills"] - df["kills"]).clip(lower=0),
    )
    # rol del jugador = el más jugado
    rol_j = df.groupby("jugador")["rol_i"].agg(lambda s: s.value_counts().idxmax())
    jugadores = rol_j.index.tolist()
    J = len(jugadores)
    idx = {j: i for i, j in enumerate(jugadores)}
    df["j"] = df["jugador"].map(idx)
    rol = rol_j.to_numpy()

    def gammas(col):
        return np.array(
            [
                _gamma(
                    df.loc[df["result"] == r, col].to_numpy(float),
                    df.loc[df["result"] == r, "minutos"].to_numpy(),
                    df.loc[df["result"] == r, "j"].to_numpy(),
                )
                for r in RES
            ]
        )

    gamma, gamma_cs = gammas("kills"), gammas("cs")
    df["efectivos"] = efectivos(df["minutos"], gamma[df["result"].to_numpy()])
    df["efectivos_cs"] = efectivos(df["minutos"], gamma_cs[df["result"].to_numpy()])

    out = {k: np.zeros((J, 2)) for k in ("kpm", "cuota", "asist", "dpm", "cspm")}
    for res in RES:
        d = df[df["result"] == res]
        w = d["w"].to_numpy()
        sumas = {
            c: np.bincount(d["j"], weights=w * d[c].to_numpy(), minlength=J)
            for c in (
                "minutos",
                "efectivos",
                "efectivos_cs",
                "kills",
                "deaths",
                "teamdeaths",
                "assists",
                "ajenas",
                "dano",
                "cs",
            )
        }
        por_rol = {
            c: np.bincount(d["rol_i"], weights=w * d[c].to_numpy(), minlength=5)[rol] for c in sumas
        }

        def enc(num, den, prior, sumas=sumas, por_rol=por_rol):
            return _encoger(sumas[num], sumas[den], por_rol[num], por_rol[den], prior)

        out["kpm"][:, res] = enc("kills", "efectivos", params.prior_minutos)
        out["dpm"][:, res] = enc("dano", "minutos", params.prior_minutos)
        out["cspm"][:, res] = enc("cs", "efectivos_cs", params.prior_minutos)
        out["cuota"][:, res] = enc("deaths", "teamdeaths", params.prior_muertes)
        out["asist"][:, res] = enc("assists", "ajenas", params.prior_asistencias)

    # dispersión y ruido por rol, con las medias ajustadas de cada jugador
    j, res = df["j"].to_numpy(), df["result"].to_numpy()
    mins = df["minutos"].to_numpy()
    mu_k = out["kpm"][j, res] * df["efectivos"].to_numpy()
    mu_d = out["dpm"][j, res] * mins
    mu_c = out["cspm"][j, res] * df["efectivos_cs"].to_numpy()
    r_kills, s_dano, s_cs = np.zeros(5), np.zeros(5), np.zeros(5)
    for r in range(5):
        m = df["rol_i"].to_numpy() == r
        r_kills[r] = _dispersion_nb(df["kills"].to_numpy()[m], mu_k[m])
        s_dano[r] = _sigma_robusta(np.log((df["dano"].to_numpy()[m] + 1) / (mu_d[m] + 1)))
        s_cs[r] = _sigma_robusta(np.log((df["cs"].to_numpy()[m] + 1) / (mu_c[m] + 1)))

    return ModeloJugadores(
        jugadores=jugadores,
        rol=rol,
        kpm=out["kpm"],
        gamma_kills=gamma,
        gamma_cs=gamma_cs,
        cuota_muertes=out["cuota"],
        ratio_asist=np.clip(out["asist"], 0, 1),
        dpm=out["dpm"],
        cspm=out["cspm"],
        r_kills=r_kills,
        sigma_dano=s_dano,
        sigma_cs=s_cs,
        partidas=np.bincount(df["j"], minlength=J),
    )


def plantillas(df: pd.DataFrame, equipos: list[str]) -> dict[str, list[str]]:
    """Los cinco titulares (orden ROLES) de la última partida de cada equipo."""
    out = {}
    for e in equipos:
        d = df[df["equipo"] == e]
        if d.empty:
            raise ValueError(f"Sin partidas de jugadores para {e!r}")
        ult = d[d["date"] == d["date"].max()]
        ult = ult[ult["gameid"] == ult["gameid"].iloc[0]]
        por_rol = dict(zip(ult["rol"], ult["jugador"], strict=True))
        out[e] = [por_rol[r] for r in ROLES]
    return out


# ----------------------------------------------------------------------------- partidas


@dataclass
class StatsPartidas:
    """(G, 2, 5): lado 0 = ganador, 1 = perdedor; slots en orden ROLES."""

    jugador: np.ndarray
    kills: np.ndarray
    muertes: np.ndarray
    asistencias: np.ndarray
    kills_equipo: np.ndarray  # (G, 2)
    dano: np.ndarray
    cs: np.ndarray


def simular_stats(
    modelo: ModeloJugadores,
    roster: np.ndarray,
    ganador: np.ndarray,
    perdedor: np.ndarray,
    minutos: np.ndarray,
    rng: np.random.Generator,
) -> StatsPartidas:
    """`roster` (T, 5): índice de jugador de cada equipo por rol."""
    jug = np.stack([roster[ganador], roster[perdedor]], axis=1)  # (G, 2, 5)
    res = np.broadcast_to(np.array([1, 0])[None, :, None], jug.shape)
    rol = modelo.rol[jug]
    d = minutos[:, None, None]

    r = modelo.r_kills[rol]
    lam = modelo.kpm[jug, res] * efectivos(d, modelo.gamma_kills[res]) * rng.gamma(r, 1.0 / r)
    kills = rng.poisson(lam)
    k_eq = kills.sum(axis=2)  # (G, 2)

    cuota = modelo.cuota_muertes[jug, res]
    cuota = cuota / cuota.sum(axis=2, keepdims=True)
    muertes = np.empty_like(kills)
    for lado in (0, 1):
        muertes[:, lado] = rng.multinomial(k_eq[:, 1 - lado], cuota[:, lado])

    ajenas = k_eq[:, :, None] - kills
    asist = rng.binomial(ajenas, modelo.ratio_asist[jug, res])

    def lognormal(sigma):
        return np.exp(sigma * rng.standard_normal(jug.shape) - sigma**2 / 2)

    dano = modelo.dpm[jug, res] * d * lognormal(modelo.sigma_dano[rol])
    cs = (
        modelo.cspm[jug, res] * efectivos(d, modelo.gamma_cs[res]) * lognormal(modelo.sigma_cs[rol])
    )
    return StatsPartidas(jug, kills, muertes, asist, k_eq, dano, cs)
