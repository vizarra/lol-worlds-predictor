"""Resumen por torneo (simulado o real) de todo lo que necesitan las preguntas.

Un `Resumen` tiene una fila por torneo: n simulaciones, o n = 1 para el torneo
real de la validación. Las preguntas solo leen el resumen, así que el torneo
real y los simulados se puntúan con exactamente el mismo código.

Etapa de cada equipo (para «quién acaba mejor»): campeón 60, finalista 50,
semifinal 40, cuartos 30, más el desempate por récord suizo (3 − derrotas);
fuera de eliminatorias, sus victorias en la suiza; −1 si no pasó del Play-In.
"""

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from lolml.crystalball import campeones as Ch
from lolml.crystalball import duracion as D
from lolml.crystalball import jugadores as J
from lolml.crystalball import motor as M

ETAPA_KO = {"cuartos": 30, "semis": 40, "final": 50}


@dataclass
class Resumen:
    n: int
    equipos: list[str]
    linaje: list[str]
    jugadores: list[str]
    campeones: list[str]
    etapa: np.ndarray  # (n, T)
    ko: np.ndarray  # (n, T) bool
    kills: np.ndarray  # (n, P)
    muertes: np.ndarray
    asistencias: np.ndarray
    kills_equipo: np.ndarray  # kills de su equipo en sus partidas
    dano: np.ndarray
    partidas_j: np.ndarray
    max_kills: np.ndarray  # (n,) máximo de kills de un jugador en una partida
    max_cs: np.ndarray  # (n,) máximo de súbditos de un jugador en una partida
    n_partidas: np.ndarray  # (n,)
    antes_32: np.ndarray  # (n,) partidas de menos de 32 minutos
    min_victoria: np.ndarray  # (n, T) partida más corta ganada (inf si ninguna)
    picks: np.ndarray  # (n, C)
    bans: np.ndarray
    victorias_c: np.ndarray
    muertes_c: np.ndarray
    distintos: np.ndarray  # (n,) campeones distintos elegidos
    p_mvp_rol: np.ndarray  # (n, 5)
    p_kills_umbral: np.ndarray | None = None  # (n,) P(alguna partida ≥ umbral), modelo del máximo


def etapas(s: M.Series, n: int, T: int) -> tuple[np.ndarray, np.ndarray]:
    """(etapa, ko) a partir de las series jugadas."""
    etapa = np.full((n, T), -1.0)
    ko = np.zeros((n, T), dtype=bool)
    suizo = s.fase == M.FASES.index("suizo")
    v = np.zeros((n, T))
    d = np.zeros((n, T))
    np.add.at(v, (s.sim[suizo], s.ganador[suizo]), 1)
    np.add.at(d, (s.sim[suizo], s.perdedor[suizo]), 1)
    jugo = (v + d) > 0
    etapa[jugo] = v[jugo]
    for fase, base in ETAPA_KO.items():
        m = s.fase == M.FASES.index(fase)
        if fase == "cuartos":
            ko[s.sim[m], s.a[m]] = True
            ko[s.sim[m], s.b[m]] = True
        etapa[s.sim[m], s.perdedor[m]] = base + (3 - d[s.sim[m], s.perdedor[m]])
        if fase == "final":
            etapa[s.sim[m], s.ganador[m]] = 60 + (3 - d[s.sim[m], s.ganador[m]])
    return etapa, ko


def p_mvp(final_ganador: np.ndarray, factor_rol: np.ndarray, previa: np.ndarray) -> np.ndarray:
    """P(rol del MVP) ∝ previa histórica × peso del rol en el equipo campeón."""
    out = np.zeros((len(final_ganador), 5))
    m = final_ganador >= 0
    w = previa[None, :] * factor_rol[final_ganador[m]]
    out[m] = w / w.sum(axis=1, keepdims=True)
    out[~m] = previa / previa.sum()
    return out


def factor_rol_equipos(
    df: pd.DataFrame, equipos: list[str], corte: pd.Timestamp, vida_media: float
) -> np.ndarray:
    """(T, 5): cuota del rol en las (kills + asistencias) de las victorias del
    equipo, relativa a la cuota media del rol."""
    d = df[df["result"] == 1].assign(
        w=J.pesos_recencia(df.loc[df["result"] == 1, "date"], corte, vida_media),
        ka=lambda x: x["kills"] + x["assists"],
    )
    d["wka"] = d["w"] * d["ka"]
    tabla = d.pivot_table(index="equipo", columns="rol", values="wka", aggfunc="sum")
    tabla = tabla.reindex(columns=list(J.ROLES)).fillna(0)
    cuota = tabla.div(tabla.sum(axis=1), axis=0)
    media = cuota.mean(axis=0)
    rel = (cuota / media).reindex(equipos).fillna(1.0)
    return rel.to_numpy()


def resumir_simulacion(
    series_por_sim: list[list[tuple]],
    fuerzas: np.ndarray,
    beta: float,
    equipos: list[str],
    linaje: list[str],
    mj: J.ModeloJugadores,
    roster: np.ndarray,  # (T, 5) índices en mj
    duracion: D.ModeloDuracion,
    mc: Ch.ModeloCampeones,
    factor_rol: np.ndarray,
    previa_mvp: np.ndarray,
    rng: np.random.Generator,
    fearless: bool = True,
    trozo: int = 2000,
    es_worlds: bool = True,
    max_kills: dict | None = None,
    umbral_kills: int = 15,
) -> Resumen:
    n, T = len(series_por_sim), len(equipos)
    P, C = 5 * T, len(mc.campeones)
    s = M.aplanar(series_por_sim, fuerzas, beta)
    M.sortear_marcadores(s, rng)
    pt = M.expandir(s, rng)
    # duración según la diferencia de fuerza (BT) de esa simulación
    dw = fuerzas[pt.sim, pt.ganador] - fuerzas[pt.sim, pt.perdedor]
    minutos = D.muestrear(duracion, dw, rng, pt.sim, worlds=es_worlds)
    # concentración de picks: τ_bo1 en las Bo1, τ en las partidas de series
    tau_bo1 = mc.tau if mc.tau_bo1 is None else mc.tau_bo1
    tau_partida = np.where(s.bo[pt.serie] == 1, tau_bo1, mc.tau)

    z = {k: np.zeros(n * P) for k in ("k", "d", "a", "ke", "dano", "pj")}
    zc = {k: np.zeros(n * C) for k in ("p", "b", "v", "m")}
    max_k, max_cs = np.zeros(n), np.zeros(n)
    corte = np.searchsorted(pt.sim, np.arange(0, n + trozo, trozo))
    for i0, i1 in zip(corte[:-1], corte[1:], strict=True):
        if i0 == i1:
            continue
        sl = slice(i0, i1)
        sim, g, p_ = pt.sim[sl], pt.ganador[sl], pt.perdedor[sl]
        st = J.simular_stats(mj, roster, g, p_, minutos[sl], rng)
        equipo = np.stack([g, p_], axis=1)[:, :, None]
        clave = (sim[:, None, None] * P + equipo * 5 + np.arange(5)[None, None, :]).ravel()
        for k, x in (
            ("k", st.kills),
            ("d", st.muertes),
            ("a", st.asistencias),
            ("ke", np.broadcast_to(st.kills_equipo[:, :, None], st.kills.shape)),
            ("dano", st.dano),
            ("pj", np.ones(st.kills.shape)),
        ):
            z[k] += np.bincount(clave, weights=np.asarray(x, float).ravel(), minlength=n * P)
        np.maximum.at(max_k, sim, st.kills.reshape(len(sim), -1).max(axis=1))
        np.maximum.at(max_cs, sim, st.cs.reshape(len(sim), -1).max(axis=1))

        dr = Ch.simular_draft(
            mc, pt.serie[sl], pt.n_en_serie[sl], minutos[sl], rng, fearless, tau_partida[sl]
        )
        cc = sim[:, None] * C + dr.picks
        zc["p"] += np.bincount(cc.ravel(), minlength=n * C)
        zc["v"] += np.bincount(cc[:, :5].ravel(), minlength=n * C)
        zc["m"] += np.bincount(
            cc.ravel(), weights=dr.muertes.ravel().astype(float), minlength=n * C
        )
        zc["b"] += np.bincount((sim[:, None] * C + dr.bans).ravel(), minlength=n * C)

    p_umbral = None
    if max_kills is not None:  # coeficientes sorteados por torneo (incertidumbre del ajuste)
        from lolml.crystalball.internacionales import p_max_supera

        coef = rng.multivariate_normal(max_kills["coef"], max_kills["cov"], n)
        pg = p_max_supera(max_kills, dw, es_worlds, umbral_kills, coef[pt.sim])
        log_ninguna = np.bincount(pt.sim, weights=np.log1p(-pg), minlength=n)
        p_umbral = 1.0 - np.exp(log_ninguna)

    min_vic = np.full((n, T), np.inf)
    np.minimum.at(min_vic, (pt.sim, pt.ganador), minutos)
    etapa, ko = etapas(s, n, T)
    fin = s.fase == M.FASES.index("final")
    campeon = np.full(n, -1)
    campeon[s.sim[fin]] = s.ganador[fin]
    picks = zc["p"].reshape(n, C)
    nombres_j = [mj.jugadores[roster[t, r]] for t in range(T) for r in range(5)]
    return Resumen(
        n=n,
        equipos=equipos,
        linaje=linaje,
        jugadores=nombres_j,
        campeones=mc.campeones,
        etapa=etapa,
        ko=ko,
        kills=z["k"].reshape(n, P),
        muertes=z["d"].reshape(n, P),
        asistencias=z["a"].reshape(n, P),
        kills_equipo=z["ke"].reshape(n, P),
        dano=z["dano"].reshape(n, P),
        partidas_j=z["pj"].reshape(n, P),
        max_kills=max_k,
        max_cs=max_cs,
        n_partidas=np.bincount(pt.sim, minlength=n),
        antes_32=np.bincount(pt.sim, weights=(minutos < 32).astype(float), minlength=n),
        min_victoria=min_vic,
        picks=picks,
        bans=zc["b"].reshape(n, C),
        victorias_c=zc["v"].reshape(n, C),
        muertes_c=zc["m"].reshape(n, C),
        distintos=(picks > 0).sum(axis=1),
        p_mvp_rol=p_mvp(campeon, factor_rol, previa_mvp),
        p_kills_umbral=p_umbral,
    )


# ----------------------------------------------------------------------------- torneo real


def resumir_real(
    con: duckdb.DuckDBPyConnection,
    liga: str,
    fases: dict[str, str],
    hasta: str,
    linaje_de: dict[str, str],
    rol_mvp: str | None,
) -> Resumen:
    """Resumen (n = 1) del torneo real. `fases`: fecha de inicio de cada fase
    ('playin', 'suizo', 'eliminatorias'); las eliminatorias se reparten por orden:
    4 cuartos, 2 semifinales y la final."""
    desde = min(fases.values())
    eq = con.execute(
        """
        SELECT gameid, date, teamname, result, gamelength / 60.0 AS minutos
        FROM oe_team WHERE league = ? AND date >= ? AND date < ? ORDER BY date
        """,
        [liga, desde, hasta],
    ).df()
    jug = con.execute(
        """
        SELECT gameid, teamname, playername, position, champion, result, kills, deaths,
               assists, teamkills, damagetochampions AS dano, minionkills AS cs
        FROM oe_player WHERE league = ? AND date >= ? AND date < ? AND position <> 'team'
        """,
        [liga, desde, hasta],
    ).df()
    bans = con.execute(
        """
        SELECT b AS champion FROM oe_team, unnest([ban1, ban2, ban3, ban4, ban5]) AS t(b)
        WHERE league = ? AND date >= ? AND date < ? AND b IS NOT NULL
        """,
        [liga, desde, hasta],
    ).df()

    equipos = sorted(eq["teamname"].unique())
    te = {e: i for i, e in enumerate(equipos)}
    T = len(equipos)
    # series: mismo par de equipos en partidas consecutivas (≤ 8 h)
    partidas = (
        eq.pivot_table(
            index=["gameid", "date"], columns="result", values="teamname", aggfunc="first"
        )
        .reset_index()
        .sort_values("date")
    )
    filas, prev, prev_f = [], None, None
    for _, r in partidas.iterrows():
        par = frozenset((r[0], r[1]))
        if par != prev or (r["date"] - prev_f) > pd.Timedelta(hours=8):
            filas.append({"inicio": r["date"], "par": par, "v": {}})
        filas[-1]["v"][r[1]] = filas[-1]["v"].get(r[1], 0) + 1
        prev, prev_f = par, r["date"]
    orden_fases = sorted(fases, key=fases.get)
    series = []
    ko = [f for f in filas if f["inicio"] >= pd.Timestamp(fases["eliminatorias"])]
    nombres_ko = ["cuartos"] * 4 + ["semis"] * 2 + ["final"]
    for f in filas:
        fase = [x for x in orden_fases if f["inicio"] >= pd.Timestamp(fases[x])][-1]
        if fase == "eliminatorias":
            fase = nombres_ko[ko.index(f)]
        a, b = sorted(f["par"])
        g = max(f["par"], key=lambda t, f=f: f["v"].get(t, 0))
        series.append((fase, te[a], te[b], 5, te[g]))
    s = M.aplanar([series], np.zeros((1, T)), 0.0)
    etapa, ko_m = etapas(s, 1, T)

    jugadores = sorted(jug["playername"].unique())
    tj = {p: i for i, p in enumerate(jugadores)}
    pj = jug["playername"].map(tj).to_numpy()
    P = len(jugadores)

    def suma(col):
        return np.bincount(pj, weights=jug[col].to_numpy(float), minlength=P)[None, :]

    campeones = sorted(set(jug["champion"]) | set(bans["champion"]))
    tc = {c: i for i, c in enumerate(campeones)}
    pc = jug["champion"].map(tc).to_numpy()
    C = len(campeones)
    partidas_eq = eq.drop_duplicates("gameid")
    min_vic = np.full((1, T), np.inf)
    gan = eq[eq["result"] == 1]
    for t, mins in zip(gan["teamname"].map(te), gan["minutos"], strict=True):
        min_vic[0, t] = min(min_vic[0, t], mins)
    p_rol = np.zeros((1, 5))
    if rol_mvp is not None:
        p_rol[0, J.ROLES.index(rol_mvp)] = 1.0
    picks = np.bincount(pc, minlength=C)[None, :].astype(float)
    return Resumen(
        n=1,
        equipos=equipos,
        linaje=[linaje_de.get(e, "?") for e in equipos],
        jugadores=jugadores,
        campeones=campeones,
        etapa=etapa,
        ko=ko_m,
        kills=suma("kills"),
        muertes=suma("deaths"),
        asistencias=suma("assists"),
        kills_equipo=suma("teamkills"),
        dano=suma("dano"),
        partidas_j=np.bincount(pj, minlength=P)[None, :].astype(float),
        max_kills=np.array([jug["kills"].max()], float),
        max_cs=np.array([jug["cs"].max()], float),
        n_partidas=np.array([len(partidas_eq)]),
        antes_32=np.array([(partidas_eq["minutos"] < 32).sum()], float),
        min_victoria=min_vic,
        picks=picks,
        bans=np.bincount(bans["champion"].map(tc), minlength=C)[None, :].astype(float),
        victorias_c=np.bincount(pc, weights=jug["result"].to_numpy(float), minlength=C)[None, :],
        muertes_c=np.bincount(pc, weights=jug["deaths"].to_numpy(float), minlength=C)[None, :],
        distintos=np.array([int((picks > 0).sum())]),
        p_mvp_rol=p_rol,
    )
