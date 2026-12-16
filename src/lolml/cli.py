"""CLI del proyecto: `uv run lolml <comando>` (sustituye al Makefile del plan)."""

import io
import sys
from pathlib import Path
from typing import Annotated

import typer

# Con la salida redirigida, Windows usa cp1252 y «≥», «λ»… revientan el comando.
for _flujo in (sys.stdout, sys.stderr):
    if isinstance(_flujo, io.TextIOWrapper):
        _flujo.reconfigure(encoding="utf-8")

app = typer.Typer(help="Predictor del Pick'Em de LoL Esports.", no_args_is_help=True)


@app.command()
def download(
    year: Annotated[
        list[int] | None, typer.Option("--year", "-y", help="Año(s) a (re)descargar.")
    ] = None,
    force: Annotated[bool, typer.Option(help="Vuelve a bajar aunque ya esté en raw.")] = False,
    archivo: Annotated[
        list[Path] | None,
        typer.Option(
            "--archivo",
            "-a",
            help="CSV anual bajado a mano (si Google Drive corta gdown). No baja nada.",
        ),
    ] = None,
) -> None:
    """Descarga los CSV anuales de Oracle's Elixir (2016–2026) a data/raw/oracles_elixir/.

    Sin opciones baja solo los que faltan. `--year 2026` vuelve a bajar ese año
    (archiva la versión anterior si cambió). `--archivo <csv>` instala un CSV
    bajado desde el navegador con las mismas reglas.
    """
    from lolml.ingest.oracles_elixir import descargar, importar

    if archivo:
        if year or force:
            raise typer.BadParameter("--archivo no se combina con --year ni --force.")
        for a in archivo:
            importar(a)
        return
    descargar(year, forzar=force or bool(year))


@app.command()
def ingest() -> None:
    """Carga raw en DuckDB (oe, oe_team, oe_player) y exporta a data/bronze."""
    from lolml.ingest.duck import ingestar

    for tabla, n in ingestar().items():
        print(f"{tabla:<10} {n:>10,} filas")


@app.command()
def inventory() -> None:
    """Partidas por liga y año -> data/inventario.csv."""
    import pandas as pd

    from lolml.ingest.duck import inventario

    df = inventario()
    tabla = df.pivot_table(index="league", columns="year", values="partidas", aggfunc="sum")
    tabla = tabla.fillna(0).astype(int)
    tabla = tabla.loc[tabla.sum(axis=1).sort_values(ascending=False).index]
    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(tabla)
    print(f"\n{len(tabla)} códigos de liga: {', '.join(sorted(tabla.index))}")
    print("Guardado en data/inventario.csv")


@app.command()
def elo() -> None:
    """Calcula el Elo por partida (ligas de la lista fija) y su log loss por temporada.

    Escribe las tablas elo_partidas y elo_equipos en DuckDB, data/gold/elo_*.csv,
    data/excepciones_elo.csv y la ventaja azul estimada en config/elo.toml.
    """
    import pandas as pd

    from lolml import paths
    from lolml.features import elo as e
    from lolml.ingest.duck import conectar
    from lolml.ligas import cargar_ligas

    params = e.cargar_params()
    con = conectar()
    partidas, malas = e.preparar_partidas(con, cargar_ligas())
    malas.to_csv(paths.DATA / "excepciones_elo.csv", index=False)

    res = e.calcular_elo(partidas, params)
    ventajas = dict(zip(res["temporada"], res["ventaja_azul"], strict=True))
    e.guardar_config(params, e.winrate_azul(res), ventajas)
    metricas = e.metricas_por_temporada(res)
    equipos = e.ratings_finales(res, params)

    con.register("res_df", res)
    con.register("equipos_df", equipos)
    con.execute("CREATE OR REPLACE TABLE elo_partidas AS SELECT * FROM res_df")
    con.execute("CREATE OR REPLACE TABLE elo_equipos AS SELECT * FROM equipos_df")
    con.close()
    paths.GOLD.mkdir(parents=True, exist_ok=True)
    metricas.to_csv(paths.GOLD / "elo_metricas.csv", index=False)
    equipos.to_csv(paths.GOLD / "elo_equipos.csv", index=False)

    print(f"{len(res):,} partidas · {len(malas)} excluidas (data/excepciones_elo.csv)")
    print(f"K={params.k} · alpha={params.alpha} · media={params.media}\n")
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(metricas.to_string(index=False))
        total = e.log_loss(res["p_blue"], res["blue_win"])
        print(f"\nLog loss global: {total:.4f}")
    nombres = (
        res.groupby("blue")["blue_name"].last().combine_first(res.groupby("red")["red_name"].last())
    )
    recientes = equipos[equipos["ultima_partida"] >= "2026-01-01"].head(20).copy()
    recientes["nombre"] = recientes["equipo"].map(nombres)
    print("\nTop 20 Elo (equipos activos en 2026):")
    print(recientes[["nombre", "elo", "ultima_liga", "partidas"]].to_string(index=False))


def _nombres(partidas):
    import pandas as pd

    pares = [
        partidas[["date", "blue", "blue_name"]].set_axis(["date", "e", "n"], axis=1),
        partidas[["date", "red", "red_name"]].set_axis(["date", "e", "n"], axis=1),
    ]
    return pd.concat(pares).sort_values("date").groupby("e")["n"].last()


@app.command()
def backtest(
    n_jobs: Annotated[int, typer.Option(help="Procesos en paralelo (-1 = todos).")] = -1,
) -> None:
    """Walk-forward en internacionales 2017–2025: elige BT y Elo con ≤2022, evalúa 2023–2025."""
    import pandas as pd

    from lolml import paths
    from lolml.features.elo import ParamsElo
    from lolml.ingest.duck import conectar
    from lolml.models import backtest as B
    from lolml.models.bt import ParamsBT

    con = conectar()
    partidas = B.cargar_partidas(con)
    lista = B.torneos(partidas)
    ajuste = [t for t in lista if t.year <= B.ANIO_FIN_AJUSTE]
    prueba = [t for t in lista if t.year > B.ANIO_FIN_AJUSTE]
    print(f"{len(ajuste)} torneos de ajuste · {len(prueba)} de prueba\n")

    tabla_bt, tabla_elo = B.buscar(partidas, ajuste, n_jobs)
    paths.GOLD.mkdir(parents=True, exist_ok=True)
    tabla_bt.to_csv(paths.GOLD / "backtest_rejilla_bt.csv", index=False)
    tabla_elo.to_csv(paths.GOLD / "backtest_rejilla_elo.csv", index=False)
    mejor = tabla_bt.iloc[0]
    pbt = ParamsBT(mejor["vida_media"], mejor["C"], mejor["peso_internacional"])
    pelo = ParamsElo(k=tabla_elo.iloc[0]["k"], alpha=tabla_elo.iloc[0]["alpha"])
    B.guardar_params_bt(pbt, pelo)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print("Mejores BT (ajuste ≤2022):")
        print(tabla_bt.head(8).to_string(index=False))
        print("\nMejores Elo congelado (ajuste ≤2022):")
        print(tabla_elo.head(4).to_string(index=False))

    pred = pd.concat(
        [
            B.walk_forward_bt(partidas, lista, pbt),
            B.walk_forward_elo(partidas, lista, pelo),
            B.walk_forward_50(partidas, lista),
        ],
        ignore_index=True,
    )
    pred["bloque"] = (
        pred["torneo"]
        .str[-4:]
        .astype(int)
        .map(lambda a: "ajuste" if a <= B.ANIO_FIN_AJUSTE else "prueba")
    )
    B.guardar_predicciones(con, pred, version="backtest-s2")
    con.close()

    filas = []
    for (bloque, modelo), g in pred.groupby(["bloque", "modelo"]):
        filas.append({"bloque": bloque, "modelo": modelo, **B.resumir(g)})
    resumen = pd.DataFrame(filas)
    resumen.to_csv(paths.GOLD / "backtest_resumen.csv", index=False)
    pt = B.por_torneo(pred)
    pt.to_csv(paths.GOLD / "backtest_por_torneo.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print("\nResumen (solo partidas entre linajes distintos):")
        print(resumen.to_string(index=False))
        print("\nLog loss por torneo de prueba:")
        x = pt[pt["torneo"].str[-4:].astype(int) > B.ANIO_FIN_AJUSTE]
        print(x.pivot(index="torneo", columns="modelo", values="log_loss").to_string())


@app.command()
def evaluar(
    anios_region: Annotated[
        int, typer.Option(help="Años previos para ordenar las regiones (línea base).")
    ] = 3,
) -> None:
    """Backtest con los hiperparámetros guardados frente a 3 líneas base, por partida y serie.

    Solo lee: no toca config/bt.toml ni la tabla `predictions`. Escribe
    data/gold/evaluacion_{resumen,calibracion,por_torneo}.csv y evaluacion_pred.parquet.
    """
    import tomllib

    import pandas as pd

    from lolml import paths
    from lolml.features.elo import ParamsElo
    from lolml.ingest.duck import conectar
    from lolml.models import backtest as B
    from lolml.models import evaluacion as V

    con = conectar(read_only=True)
    partidas = B.cargar_partidas(con)
    con.close()
    lista = B.torneos(partidas)
    pbt = B.cargar_params_bt()
    cfg = tomllib.loads((paths.CONFIG / "bt.toml").read_text(encoding="utf-8"))
    pelo = ParamsElo(**cfg.get("elo_mejor", {}))
    pred = pd.concat(
        [
            B.walk_forward_bt(partidas, lista, pbt),
            V.walk_forward_region(partidas, lista, anios_region),
            B.walk_forward_elo(partidas, lista, pelo),
            B.walk_forward_50(partidas, lista),
        ],
        ignore_index=True,
    )
    pred["bloque"] = [
        "ajuste" if int(t[-4:]) <= B.ANIO_FIN_AJUSTE else "prueba" for t in pred["torneo"]
    ]
    res = V.resumen(pred)
    prueba = pred[pred["bloque"] == "prueba"]
    cal = pd.concat(
        [V.calibracion(g).assign(modelo=m) for m, g in prueba.groupby("modelo") if m != "50%"],
        ignore_index=True,
    )
    pt = B.por_torneo(pred)
    paths.GOLD.mkdir(parents=True, exist_ok=True)
    res.to_csv(paths.GOLD / "evaluacion_resumen.csv", index=False)
    cal.to_csv(paths.GOLD / "evaluacion_calibracion.csv", index=False)
    pt.to_csv(paths.GOLD / "evaluacion_por_torneo.csv", index=False)
    pred.to_parquet(paths.GOLD / "evaluacion_pred.parquet", index=False)

    print(f"BT {pbt} · Elo k={pelo.k} α={pelo.alpha} · región: {anios_region} años previos\n")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("Partidas internacionales (entre linajes distintos) y series:")
        print(res.to_string(index=False))
        print("\nCalibración en la prueba 2023–2025 (favorito):")
        print(cal.to_string(index=False))


@app.command()
def informe(
    idioma: Annotated[
        str, typer.Option(help="es (README) o en: la versión inglesa añade .en al nombre.")
    ] = "es",
) -> None:
    """Gráficos del README (docs/img/) a partir de los CSV de `lolml evaluar`."""
    import pandas as pd

    from lolml import informe as I
    from lolml import paths

    faltan = [
        f
        for f in ("evaluacion_resumen.csv", "evaluacion_calibracion.csv")
        if not (paths.GOLD / f).exists()
    ]
    if faltan:
        typer.echo(f"Faltan {faltan} en data/gold: ejecuta antes `lolml evaluar`.", err=True)
        raise typer.Exit(1)
    if idioma not in I.TXT:
        typer.echo(f"Idioma no admitido: {idioma}. Opciones: {', '.join(I.TXT)}.", err=True)
        raise typer.Exit(1)
    img = paths.ROOT / "docs" / "img"
    sufijo = "" if idioma == "es" else f".{idioma}"
    hechos = [
        I.comparacion(
            pd.read_csv(paths.GOLD / "evaluacion_resumen.csv"),
            img / f"comparacion{sufijo}.png",
            idioma=idioma,
        ),
        I.calibracion(
            pd.read_csv(paths.GOLD / "evaluacion_calibracion.csv"),
            img / f"calibracion{sufijo}.png",
            idioma=idioma,
        ),
    ]
    for h in hechos:
        print(h.relative_to(paths.ROOT).as_posix())


@app.command()
def bt(
    top: Annotated[int, typer.Option(help="Equipos a mostrar.")] = 20,
) -> None:
    """Ajusta el Bradley–Terry hasta hoy y muestra el top de equipos activos en 2026."""
    import pandas as pd

    from lolml import paths
    from lolml.ingest.duck import conectar
    from lolml.models import backtest as B
    from lolml.models import bt as BT

    con = conectar(read_only=True)
    partidas = B.cargar_partidas(con)
    con.close()
    params = B.cargar_params_bt()
    corte = partidas["date"].max() + pd.Timedelta(days=1)
    m = BT.ajustar(partidas, corte, params)
    activos = set(partidas.loc[partidas["date"] >= "2026-01-01", "blue"]) | set(
        partidas.loc[partidas["date"] >= "2026-01-01", "red"]
    )
    tab = BT.tabla_fuerzas(m, [e for e in m.columnas if e in activos])
    tab.insert(0, "nombre", tab["equipo"].map(_nombres(partidas)))
    paths.GOLD.mkdir(parents=True, exist_ok=True)
    tab.to_csv(paths.GOLD / "bt_fuerzas_2026.csv", index=False)
    lins = {c[4:]: m.coef[i] for c, i in m.indice.items() if c.startswith("lin:")}
    print(f"{params} · corte {corte.date()} · β azul = {m.beta:.3f}\n")
    print("Nivel por linaje (λ, logits):")
    print(", ".join(f"{k} {v:+.2f}" for k, v in sorted(lins.items(), key=lambda x: -x[1])))
    print(f"\nTop {top} equipos activos en 2026:")
    with pd.option_context("display.float_format", "{:.3f}".format):
        print(tab.head(top)[["nombre", "linaje", "fuerza", "se", "elo_eq"]].to_string())


def _clave_equipo(partidas, nombre: str) -> str:
    """Clave (teamid o teamname) más reciente de un equipo a partir de su nombre."""
    nombres = _nombres(partidas)
    claves = nombres[nombres == nombre].index.tolist()
    if not claves:
        raise typer.BadParameter(f"Equipo no encontrado en OE: {nombre!r}")
    if len(claves) > 1:  # varias claves con el mismo nombre: la de partida más reciente
        ult = {
            k: partidas.loc[(partidas["blue"] == k) | (partidas["red"] == k), "date"].max()
            for k in claves
        }
        return max(ult, key=ult.get)
    return claves[0]


@app.command()
def playin(
    config: Annotated[str, typer.Option(help="Cuadro del Play-In.")] = "config/playin_2026.toml",
    muestras: Annotated[int, typer.Option(help="Muestras de incertidumbre.")] = 4000,
    corte: Annotated[str | None, typer.Option(help="Fecha de emisión (por defecto hoy).")] = None,
    seed: int = 7,
) -> None:
    """Probabilidades del Play-In (doble eliminación Bo5) con el Bradley–Terry."""
    import tomllib

    import numpy as np
    import pandas as pd

    from lolml import paths
    from lolml.ingest.duck import conectar
    from lolml.models import backtest as B
    from lolml.models import bt as BT
    from lolml.sim.playin import simular_playin

    cfg = tomllib.loads((paths.ROOT / config).read_text(encoding="utf-8"))
    con = conectar()
    partidas = B.cargar_partidas(con)
    params = B.cargar_params_bt()
    fecha = pd.Timestamp(corte) if corte else pd.Timestamp.now().normalize()
    m = BT.ajustar(partidas, fecha, params)

    nombres = [n for par in cfg["ronda1"] for n in par]
    claves = [_clave_equipo(partidas, n) for n in nombres]
    ronda1 = [(0, 1), (2, 3)]
    rng = np.random.default_rng(seed)
    fuerzas = m.muestrear_fuerzas(claves, muestras, rng)
    puntual = np.array([[m.fuerza(k) for k in claves]])
    bo = cfg.get("best_of", 5)

    print(f"{cfg['torneo']} · emisión {fecha.date()} · {params} · β={m.beta:.3f}\n")
    tab = BT.tabla_fuerzas(m, claves)
    tab.insert(0, "nombre", tab["equipo"].map(dict(zip(claves, nombres, strict=True))))
    print(tab[["nombre", "linaje", "fuerza", "se", "elo_eq"]].to_string(index=False), "\n")

    filas_pred = []
    for formato in ("A", "B"):
        c, series = simular_playin(fuerzas, m.beta, ronda1, bo, formato)
        c0, _ = simular_playin(puntual, m.beta, ronda1, bo, formato)
        principal = formato == cfg.get("formato", "A")
        titulo = "PRINCIPAL" if principal else "comprobación"
        print(f"=== Formato {formato} ({titulo}) · P(ganar el Play-In)")
        orden = np.argsort(-c)
        for i in orden:
            print(f"  {nombres[i]:<14} {c[i]:6.1%}   (sin incertidumbre: {c0[i]:6.1%})")
        if principal:
            print("\n  Series (P se juega · P gana el primero):")
            rondas = ["R1", "Final superior", "Ronda inferior", "Final inferior", "Gran final"]
            for (ronda, i, j), (pj, pg) in sorted(
                series.items(), key=lambda x: (rondas.index(x[0][0]), -x[1][0])
            ):
                print(f"  {ronda:<15} {nombres[i]:>13} vs {nombres[j]:<13} {pj:6.1%} · {pg:6.1%}")
                filas_pred.append(
                    {
                        "modelo": "bt-serie",
                        "params": str(params.dict()),
                        "torneo": cfg["torneo"],
                        "emitida": fecha,
                        "gameid": f"{ronda}: {nombres[i]} vs {nombres[j]}",
                        "date": pd.NaT,
                        "blue": claves[i],
                        "red": claves[j],
                        "internacional": True,
                        "p_blue": pg,
                        "blue_win": None,
                    }
                )
            filas_pred += [
                {
                    "modelo": "bt-campeon",
                    "params": str(params.dict()),
                    "torneo": cfg["torneo"],
                    "emitida": fecha,
                    "gameid": f"Gana el Play-In: {nombres[i]}",
                    "date": pd.NaT,
                    "blue": claves[i],
                    "red": None,
                    "internacional": True,
                    "p_blue": float(c[i]),
                    "blue_win": None,
                }
                for i in range(4)
            ]
        print()
    pred = pd.DataFrame(filas_pred)
    B.guardar_predicciones(con, pred, version=f"playin-{fecha.date()}")
    con.close()
    print(f"Guardado en predictions (version playin-{fecha.date()})")


def _preparar_suizo(config: str, n: int, corte: str | None, seed: int, series: bool = False):
    """Ajusta el BT y simula la fase suiza (con el Play-In encadenado).

    Lo comparten `swiss` y `bracket`, así que el cuadro provisional sale de
    exactamente las mismas simulaciones que los picks suizos. Con `series`, guarda
    además cada serie jugada (ctx.series), sin cambiar ningún resultado.
    """
    import tomllib
    from types import SimpleNamespace

    import numpy as np
    import pandas as pd

    from lolml import paths
    from lolml.ingest.duck import conectar
    from lolml.models import backtest as B
    from lolml.models import bt as BT
    from lolml.sim import suizo as S
    from lolml.sim.playin import ganador_aleatorio, matriz_series

    cfg = tomllib.loads((paths.ROOT / config).read_text(encoding="utf-8"))
    pcfg = tomllib.loads((paths.ROOT / cfg["playin"]).read_text(encoding="utf-8"))
    hueco_nombre = cfg["hueco"]
    con = conectar()
    partidas = B.cargar_partidas(con)
    fecha = pd.Timestamp(corte) if corte else pd.Timestamp.now().normalize()
    params = B.cargar_params_bt()
    m = BT.ajustar(partidas, fecha, params)

    suizos = [e for k in sorted(cfg["bombos"]) for e in cfg["bombos"][k] if e != hueco_nombre]
    playin_eq = [e for par in pcfg["ronda1"] for e in par]
    nombres = suizos + playin_eq
    claves = [_clave_equipo(partidas, e) for e in nombres]
    idx = {e: i for i, e in enumerate(nombres)}
    hueco = len(nombres)  # índice ficticio de la plaza del Play-In
    idx[hueco_nombre] = hueco
    region = [m.linaje_actual.get(k, "?") for k in claves]

    rng = np.random.default_rng(seed)
    fuerzas = m.muestrear_fuerzas(claves, n, rng)
    pi = [idx[e] for e in playin_eq]
    r1_playin = [(2 * k, 2 * k + 1) for k in range(len(pcfg["ronda1"]))]
    bo_playin = pcfg.get("best_of", 5)

    def resolver(f, rng, registro=None):
        P = matriz_series(f[pi], m.beta, bo_playin)
        reg = [] if registro is not None else None
        g = ganador_aleatorio(P, r1_playin, rng, pcfg.get("formato", "A"), reg)
        if registro is not None:
            registro += [(pi[a], pi[b], pi[w]) for a, b, w in reg]
        return pi[g]

    bombos = [[idx[e] for e in cfg["bombos"][k]] for k in sorted(cfg["bombos"])]
    cruces = cfg.get("ronda1", {}).get("cruces", [])
    ronda1 = [(idx[a], idx[b]) for a, b in cruces] or None
    if ronda1 and len(ronda1) != 8:
        raise typer.BadParameter("La ronda 1 debe tener 8 cruces")
    lista_series: list | None = [] if series else None
    res = S.simular_suizo(
        fuerzas,
        m.beta,
        S.regla_bo(cfg["regla_bo"]),
        rng,
        ronda1,
        bombos,
        region,
        resolver,
        hueco,
        series=lista_series,
        bo_playin=bo_playin,
    )
    return SimpleNamespace(
        series=lista_series,
        partidas=partidas,
        cfg=cfg,
        con=con,
        fecha=fecha,
        params=params,
        m=m,
        nombres=nombres,
        claves=claves,
        idx=idx,
        region=region,
        rng=rng,
        fuerzas=fuerzas,
        ronda1=ronda1,
        res=res,
    )


@app.command()
def swiss(
    config: Annotated[str, typer.Option(help="Fase suiza.")] = "config/suizo_2026.toml",
    n: Annotated[int, typer.Option(help="Simulaciones.")] = 20_000,
    corte: Annotated[str | None, typer.Option(help="Fecha de emisión (por defecto hoy).")] = None,
    seed: int = 7,
) -> None:
    """Simula la fase suiza con incertidumbre y propone los picks óptimos del Pick'Em."""
    import numpy as np
    import pandas as pd

    from lolml import paths
    from lolml.models import backtest as B
    from lolml.sim import suizo as S

    ctx = _preparar_suizo(config, n, corte, seed)
    cfg, con, fecha, params = ctx.cfg, ctx.con, ctx.fecha, ctx.params
    nombres, claves, idx, region = ctx.nombres, ctx.claves, ctx.idx, ctx.region
    res, ronda1 = ctx.res, ctx.ronda1
    dist = S.distribucion(res)
    tabla = pd.DataFrame(dist, columns=S.RECORDS)
    tabla.insert(0, "equipo", nombres)
    tabla.insert(1, "linaje", region)
    tabla["juega"] = tabla[S.RECORDS].sum(axis=1)
    tabla["avanza"] = tabla[["3-0", "3-1", "3-2"]].sum(axis=1)
    tabla = tabla.sort_values("avanza", ascending=False)
    paths.GOLD.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(paths.GOLD / "suizo_distribucion.csv", index=False)

    origen = "sorteo oficial" if ronda1 else "sorteo SIMULADO (falta el del 18-oct)"
    print(f"{cfg['torneo']} · {n:,} simulaciones · ronda 1: {origen} · regla {cfg['regla_bo']}")
    print(f"emisión {fecha.date()} · {params}\n")
    with pd.option_context("display.width", 200, "display.float_format", "{:.1%}".format):
        print(tabla.to_string(index=False))

    pk = cfg["pickem"]
    inc = pk.get("avanza_incluye_3_0", False)
    picks = S.optimizar_picks(dist, nombres, pk["cupos"], inc)
    hits = S.aciertos_por_simulacion(res, [(c, idx[e]) for c, e, _ in picks], inc)
    print(f"\nPicks óptimos (cupos {pk['cupos']}):")
    for cat, e, p in picks:
        print(f"  {cat:<7} {e:<22} {p:6.1%}")
    print(f"\nAciertos esperados: {hits.mean():.2f} de {len(picks)}")
    dist_hits = np.bincount(hits, minlength=len(picks) + 1) / len(hits)
    print(
        "P(≥ k aciertos): "
        + " · ".join(f"{k}: {dist_hits[k:].sum():.0%}" for k in range(len(picks) + 1))
    )

    filas = []
    for _, f in tabla.iterrows():
        for r in [*S.RECORDS, "avanza"]:
            filas.append(
                {
                    "modelo": "bt-suizo",
                    "params": str(params.dict()),
                    "torneo": cfg["torneo"],
                    "emitida": fecha,
                    "gameid": f"{f['equipo']}: {r}",
                    "date": pd.NaT,
                    "blue": claves[idx[f["equipo"]]],
                    "red": None,
                    "internacional": True,
                    "p_blue": float(f[r]),
                    "blue_win": None,
                }
            )
    sufijo = "oficial" if ronda1 else "provisional"
    B.guardar_predicciones(con, pd.DataFrame(filas), version=f"suizo-{fecha.date()}-{sufijo}")
    con.close()


@app.command()
def bracket(
    config: Annotated[str, typer.Option(help="Eliminatorias.")] = "config/bracket_2026.toml",
    n: Annotated[int, typer.Option(help="Simulaciones.")] = 20_000,
    corte: Annotated[str | None, typer.Option(help="Fecha de emisión (por defecto hoy).")] = None,
    seed: int = 7,
    guardar: Annotated[
        bool, typer.Option(help="Guardar en predictions y gold (desactivar en pruebas).")
    ] = True,
) -> None:
    """Probabilidades por ronda de las eliminatorias (Bo5) y cuadro óptimo del Pick'Em."""
    import tomllib

    import numpy as np
    import pandas as pd

    from lolml import paths
    from lolml.ingest.duck import conectar
    from lolml.models import backtest as B
    from lolml.models import bt as BT
    from lolml.sim import bracket as K

    cfg = tomllib.loads((paths.ROOT / config).read_text(encoding="utf-8"))
    bo = cfg.get("best_of", 5)
    sorteo = cfg.get("sorteo", {})
    cuartos_cfg = cfg.get("cuadro", {}).get("cuartos", [])
    oficial = bool(cuartos_cfg)

    if oficial:
        nombres = [e for par in cuartos_cfg for e in par]
        if len(cuartos_cfg) != 4 or len(set(nombres)) != 8:
            raise typer.BadParameter("Los cuartos deben ser 4 cruces de 8 equipos distintos")
        con = conectar()
        partidas = B.cargar_partidas(con)
        fecha = pd.Timestamp(corte) if corte else pd.Timestamp.now().normalize()
        params = B.cargar_params_bt()
        m = BT.ajustar(partidas, fecha, params)
        claves = [_clave_equipo(partidas, e) for e in nombres]
        region = [m.linaje_actual.get(k, "?") for k in claves]
        rng = np.random.default_rng(seed)
        fuerzas = m.muestrear_fuerzas(claves, n, rng)
        cuartos = [(0, 1), (2, 3), (4, 5), (6, 7)]
        cruces, gan = K.simular_cuadro(fuerzas, m.beta, rng, cuartos=cuartos, bo=bo)
        origen = "cuartos OFICIALES"
    else:
        ctx = _preparar_suizo(cfg["suizo"], n, corte, seed)
        con, fecha, params, m = ctx.con, ctx.fecha, ctx.params, ctx.m
        nombres, claves, region = ctx.nombres, ctx.claves, ctx.region
        cruces, gan = K.simular_cuadro(
            ctx.fuerzas,
            m.beta,
            ctx.rng,
            resultados=ctx.res,
            region=region,
            mitades_opuestas=sorteo.get("mitades_opuestas", True),
            misma_region=sorteo.get("misma_region", True),
            bo=bo,
        )
        origen = "cuadro SIMULADO desde la fase suiza (faltan los cuartos oficiales)"

    columnas = ["cuartos", "semis", "final", "campeon"]
    tabla = pd.DataFrame(K.prob_rondas(cruces, gan, len(nombres)), columns=columnas)
    tabla.insert(0, "equipo", nombres)
    tabla.insert(1, "linaje", region)
    tabla = tabla[tabla["cuartos"] > 0].sort_values(["campeon", "final"], ascending=False)
    print(f"{cfg['torneo']} · {n:,} simulaciones · Bo{bo} · {origen}")
    if not oficial:
        print(
            f"sorteo: mitades_opuestas={sorteo.get('mitades_opuestas', True)} · "
            f"misma_region={sorteo.get('misma_region', True)}"
        )
    print(f"emisión {fecha.date()} · {params}\n")
    with pd.option_context("display.width", 200, "display.float_format", "{:.1%}".format):
        print(tabla.to_string(index=False))

    if oficial:
        puntos = cfg["pickem"]["puntos"]
        mejores, media, pts = K.optimizar_cuadro(gan, cuartos, puntos)
        mejor = mejores[0]
        etiquetas = ["Q1", "Q2", "Q3", "Q4", "Semifinal 1", "Semifinal 2", "Campeón"]
        print(f"\nCuadro óptimo (puntos por ronda {puntos}):")
        for c, (et, t) in enumerate(zip(etiquetas, mejor, strict=True)):
            p_ok = (gan[:, c] == t).mean()
            print(f"  {et:<12} {nombres[t]:<22} {p_ok:6.1%}")
        maximo = K.pesos_casillas(puntos).sum()
        print(f"\nPuntos esperados: {media[0]:.2f} de {maximo:g}")
        valores, cuenta = np.unique(pts, return_counts=True)
        cola = np.cumsum(cuenta[::-1])[::-1] / len(pts)
        print(
            "P(≥ k puntos): "
            + " · ".join(f"{v:g}: {c:.0%}" for v, c in zip(valores, cola, strict=True))
        )
        print("\nAlternativas (puntos esperados · casillas que cambian):")
        for cuadro, e in zip(mejores[1:6], media[1:6], strict=True):
            cambios = ", ".join(
                f"{etiquetas[c]} {nombres[t]}" for c, t in enumerate(cuadro) if t != mejor[c]
            )
            print(f"  {e:.2f}  {cambios}")
    else:
        print("\nEl cuadro óptimo se calcula con los cuartos oficiales ([cuadro] cuartos).")

    if not guardar:
        con.close()
        return
    paths.GOLD.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(paths.GOLD / "bracket_rondas.csv", index=False)
    filas = []
    for _, f in tabla.iterrows():
        for r in columnas:
            filas.append(
                {
                    "modelo": "bt-cuadro",
                    "params": str(params.dict()),
                    "torneo": cfg["torneo"],
                    "emitida": fecha,
                    "gameid": f"{f['equipo']}: {r}",
                    "date": pd.NaT,
                    "blue": claves[nombres.index(f["equipo"])],
                    "red": None,
                    "internacional": True,
                    "p_blue": float(f[r]),
                    "blue_win": None,
                }
            )
    sufijo = "oficial" if oficial else "provisional"
    version = f"cuadro-{fecha.date()}-{sufijo}"
    B.guardar_predicciones(con, pd.DataFrame(filas), version=version)
    con.close()
    print(f"\nGuardado en predictions (version {version})")


def _previa_mvp(cfg: dict, anio: int):
    """Frecuencia suavizada del rol del MVP en las finales anteriores a `anio`."""
    import numpy as np

    from lolml.crystalball.jugadores import ROLES

    mvp = cfg["mvp_finales"]
    cuenta = np.full(5, float(mvp.get("suavizado", 1.0)))
    for k, v in mvp.items():
        if k.isdigit() and int(k) < anio:
            cuenta[ROLES.index(v["rol"])] += 1
    return cuenta


def _calibrar_tau(cfg: dict, con, params, partidas, corte):
    """(τ_serie, τ_bo1) con los eventos internacionales Fearless anteriores al corte.

    Devuelve (Calibracion, tabla) con una fila por evento usado o descartado.
    """
    import numpy as np
    import pandas as pd

    from lolml.crystalball import campeones as Ch
    from lolml.crystalball import internacionales as I

    c = cfg["calibracion"]
    ev = I.eventos(partidas, corte, c["desde"])
    refs, filas = [], []
    for nombre, d in ev.groupby("evento", sort=False):
        liga = d["league"].iloc[0]
        desde = d["date"].min().normalize()
        hasta = d["date"].max().normalize() + pd.Timedelta(days=1)
        est = Ch.estructura_real(con, liga, str(desde.date()), str(hasta.date()))
        fila = {
            "evento": nombre,
            "partidas": est.partidas,
            "distintos": est.distintos,
            "bo1": int(Ch.es_bo1(est.serie).sum()),
            "fearless": est.series_con_repeticion == 0,
        }
        filas.append(fila)
        if not fila["fearless"]:
            continue
        parche = con.execute(
            "SELECT mode(patch) FROM oe_team WHERE league = ? AND date >= ? AND date < ?",
            [liga, desde, hasta],
        ).fetchone()[0]
        picks, bans = Ch.cargar(con, desde)
        refs.append((Ch.ajustar(picks, bans, parche, params), est))
    calib = Ch.calibrar_tau(
        refs,
        np.array(c["rejilla_serie"], float),
        np.array(c["rejilla_bo1"], float),
        n_rep=c.get("n_rep", 60),
    )
    usados = [f for f in filas if f["fearless"]]
    for f, sim, loo in zip(usados, calib.en_optimo, calib.loo, strict=True):
        f["simulados"], f["dejando_fuera"] = float(sim), float(loo)
    return calib, pd.DataFrame(filas)


def _modelo_duracion(cfg: dict, ctx):
    from lolml.crystalball import duracion as D

    minutos = ctx.con.execute(
        "SELECT gameid, any_value(gamelength) / 60.0 AS minutos FROM oe_team GROUP BY gameid"
    ).df()
    datos = D.preparar(
        ctx.partidas,
        minutos,
        ctx.fecha,
        ctx.params,
        cfg["modelo"]["duracion"].get("anios_internacionales", 3),
    )
    return D.ajustar(datos), datos


def _tasas_partida(cfg: dict, ctx):
    """P9 y P10: partidas de internacionales con algún jugador ≥ umbral."""
    from lolml.crystalball import internacionales as I

    q = cfg["preguntas"]
    ev = I.eventos(ctx.partidas, ctx.fecha, cfg["calibracion_partida"]["desde"])
    tabla = I.conteos(ctx.con, ev, q["p9"]["umbral"], q["p10"]["umbral"])
    n = int(tabla["partidas"].sum())
    tasas = {
        "p9": (int(tabla["partidas_kills"].sum()), n),
        "p10": (int(tabla["partidas_cs"].sum()), n),
    }
    if q["p9"].get("modelo") == "poisson":  # efecto Worlds + efecto por año
        r = I.poisson_worlds(
            tabla, "partidas_kills", ctx.fecha.year, sd_previa=q["p9"].get("sd_previa", 1.0)
        )
        w = r["coef"]["Worlds"]
        tasas["p9"] = {"tasa": r["tasa"], "worlds": f"{w[0]:+.2f} [{w[1]:+.2f}, {w[2]:+.2f}]"}
    return tasas, tabla


def _crystalball(config: str, n: int, corte: str | None, seed: int):
    """Simula el torneo completo y responde: (ctx, cfg, respuestas, info, resumen)."""
    import tomllib

    import numpy as np

    from lolml import paths
    from lolml.crystalball import campeones as Ch
    from lolml.crystalball import jugadores as J
    from lolml.crystalball import preguntas as Q
    from lolml.crystalball import resumen as R
    from lolml.sim import bracket as K

    cfg = tomllib.loads((paths.ROOT / config).read_text(encoding="utf-8"))
    bcfg = tomllib.loads((paths.ROOT / cfg["bracket"]).read_text(encoding="utf-8"))
    ctx = _preparar_suizo(cfg["suizo"], n, corte or cfg.get("corte"), seed, series=True)
    # eliminatorias: la misma llamada que `bracket` (mismo rng, mismas simulaciones)
    sorteo = bcfg.get("sorteo", {})
    cuartos = [(ctx.idx[a], ctx.idx[b]) for a, b in bcfg.get("cuadro", {}).get("cuartos", [])]
    K.simular_cuadro(
        ctx.fuerzas,
        ctx.m.beta,
        ctx.rng,
        cuartos=cuartos or None,
        resultados=None if cuartos else ctx.res,
        region=ctx.region,
        mitades_opuestas=sorteo.get("mitades_opuestas", True),
        misma_region=sorteo.get("misma_region", True),
        bo=bcfg.get("best_of", 5),
        series=ctx.series,
    )
    fecha, con = ctx.fecha, ctx.con
    pj = J.ParamsJugadores(**cfg["modelo"]["jugadores"])
    df = J.cargar_partidas_jugadores(con, fecha)
    mj = J.ajustar(df, fecha, pj)
    pl = J.plantillas(df, ctx.claves)
    roster = np.array([[mj.indice[p] for p in pl[k]] for k in ctx.claves])
    md, datos_dur = _modelo_duracion(cfg, ctx)
    mk = None
    if cfg["preguntas"]["p9"].get("modelo") == "max_kills":
        from lolml.crystalball import internacionales as I

        mk = I.ajustar_max_kills(I.datos_max_kills(con, datos_dur), fecha.year)
    pc = Ch.ParamsCampeones(**cfg["modelo"]["campeones"])
    picks, bans = Ch.cargar(con, fecha)
    mc = Ch.ajustar(picks, bans, cfg["parche"], pc)
    calib, tabla_calib = _calibrar_tau(cfg, con, pc, ctx.partidas, fecha)
    mc.tau, mc.tau_bo1 = calib.tau, calib.tau_bo1
    tasas, tabla_tasas = _tasas_partida(cfg, ctx)
    previa = _previa_mvp(cfg, fecha.year)
    factor = R.factor_rol_equipos(df, ctx.claves, fecha, pj.vida_media_dias)
    res = R.resumir_simulacion(
        ctx.series,
        ctx.fuerzas,
        ctx.m.beta,
        ctx.nombres,
        ctx.region,
        mj,
        roster,
        md,
        mc,
        factor,
        previa,
        np.random.default_rng([seed, 1]),
        cfg.get("fearless", True),
        trozo=500,
        es_worlds=cfg.get("es_worlds", True),
        max_kills=mk,
        umbral_kills=cfg["preguntas"]["p9"]["umbral"],
    )
    resp = Q.responder(res, cfg, np.random.default_rng([seed, 2]), tasas, calib.sigma_modelo)
    info = {
        "tau": (calib.tau, calib.tau_bo1),
        "calib": calib,
        "calibracion": tabla_calib,
        "tasas": tabla_tasas,
        "duracion": md,
        "max_kills": mk,
        "previa_mvp": previa,
        "plantillas": pl,
    }
    return ctx, cfg, resp, info, res


def _formato_valor(v: float, tipo: str) -> str:
    return f"{v:5.1f} pts" if tipo == "ranking" else f"{v:6.1%}"


def _imprimir_respuestas(resp, n_alt: int = 2) -> None:
    for r in resp:
        alt = " · ".join(f"{e} {_formato_valor(v, r.tipo)}" for e, v in r.opciones[1 : 1 + n_alt])
        elegido = _formato_valor(r.opciones[0][1], r.tipo)
        print(f"{r.id:>2}. {r.texto:<44} → {r.eleccion:<24} {elegido}  | {alt}")
        extra = {k: v for k, v in r.detalle.items() if k != "P(1/2/3)"}
        if extra:
            partes = [
                f"{k}: {v:.3g}" if isinstance(v, float) else f"{k}: {v}" for k, v in extra.items()
            ]
            print("      " + " · ".join(partes))


@app.command()
def crystalball(
    config: Annotated[str, typer.Option(help="Crystal Ball.")] = "config/crystalball_2026.toml",
    n: Annotated[int, typer.Option(help="Simulaciones.")] = 20_000,
    corte: Annotated[str | None, typer.Option(help="Fecha de emisión (por defecto hoy).")] = None,
    seed: int = 7,
    guardar: Annotated[bool, typer.Option(help="Guardar en predictions y gold.")] = True,
) -> None:
    """Responde las 18 preguntas de la Crystal Ball (y valida si el TOML trae [validacion])."""
    import json

    import numpy as np
    import pandas as pd

    from lolml import paths
    from lolml.crystalball import preguntas as Q
    from lolml.crystalball import resumen as R
    from lolml.models import backtest as B

    ctx, cfg, resp, info, res = _crystalball(config, n, corte, seed)
    print(f"{cfg['torneo']} · {n:,} simulaciones · emisión {ctx.fecha.date()} · {ctx.params}")
    md = info["duracion"]
    print(
        f"partidas por torneo: media {res.n_partidas.mean():.1f} "
        f"(mín {res.n_partidas.min()}, máx {res.n_partidas.max()})"
    )
    print(
        f"duración: log(min) = {md.coef[0]:.3f} {md.coef[1]:+.4f}·Δ {md.coef[2]:+.4f}·Δ² "
        f"(σ residuo {md.residuos.std():.3f}; {md.n} partidas, "
        f"{md.n_internacional} internacionales)"
    )
    tau, tau_bo1 = info["tau"]
    cal = info["calib"]
    print(
        f"campeones: τ series = {tau} · τ Bo1 = {tau_bo1} · dejando uno fuera: sesgo "
        f"{cal.sesgo:+.1f}, σ de calibración {cal.sigma_modelo:.1f} campeones"
    )
    print(
        f"efecto de torneo en la duración: σ = {md.sigma_evento:.3f} (log) · efecto Worlds "
        f"{md.efecto_worlds:+.3f} ± {md.se_worlds:.3f} · años {md.efectos_anio}"
    )
    with pd.option_context("display.width", 200, "display.float_format", "{:.1f}".format):
        print(info["calibracion"].to_string(index=False))
    t = info["tasas"]
    mk = info["max_kills"]
    if mk is not None:
        coefs = " · ".join(
            f"{n} {c:+.3f}±{e:.3f}"
            for n, c, e in zip(mk["nombres"], mk["coef"], np.sqrt(np.diag(mk["cov"])), strict=True)
        )
        print(f"P9, máximo de kills ~ c + NB (c = {mk['c']}, r = {mk['r']:.1f}): {coefs}")
    print("P9/P10, eventos internacionales de referencia:")
    print(
        t[["evento", "partidas", "partidas_kills", "partidas_cs", "max_kills", "max_cs"]].to_string(
            index=False
        )
    )
    print()
    _imprimir_respuestas(resp)

    val = cfg.get("validacion")
    filas = None
    if val:
        linaje_de = dict(zip(ctx.nombres, ctx.region, strict=True))
        real = R.resumir_real(
            ctx.con, val["liga"], val["fases"], val["hasta"], linaje_de, val.get("rol_mvp")
        )
        resp_real = Q.responder(real, cfg, np.random.default_rng(0))
        filas = Q.puntuar(resp, resp_real)
        print(f"\nValidación contra el torneo real ({val['liga']} {val['fases']['suizo'][:4]}):")
        for f, r in zip(filas, resp, strict=True):
            marca = "OK" if f["acierto"] else "--"
            pts = f" ({f['puntos']:.0f} pts)" if f["puntos"] is not None else ""
            print(
                f"  {marca} {f['id']:>2}. {r.texto:<44} {f['eleccion']:<22} real: {f['real']}{pts}"
            )
        aciertos = sum(f["acierto"] for f in filas)
        puntos = sum(f["puntos"] or 0 for f in filas)
        print(
            f"\nAciertos: {aciertos} de {len(filas)} · puntos en preguntas de ranking: {puntos:.0f}"
        )

    if not guardar:
        ctx.con.close()
        return
    paths.GOLD.mkdir(parents=True, exist_ok=True)
    salida = [
        {
            "id": r.id,
            "pregunta": r.texto,
            "tipo": r.tipo,
            "eleccion": r.eleccion,
            "opciones": r.opciones[:10],
            "detalle": r.detalle,
        }
        for r in resp
    ]
    base = "crystalball_validacion" if val else "crystalball_2026"
    (paths.GOLD / f"{base}.json").write_text(
        json.dumps(salida, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )
    # para el informe: distribuciones por torneo, metadatos y, en la validación, la puntuación
    Q.distribuciones(res, cfg, resp).to_parquet(paths.GOLD / f"{base}_sims.parquet", index=False)
    datos_hasta = ctx.con.execute("SELECT max(date) FROM oe_team").fetchone()[0]
    meta = {
        "torneo": cfg["torneo"],
        "config": config,
        "emision": str(ctx.fecha.date()),
        "datos_hasta": str(pd.Timestamp(datos_hasta).date()),
        "n": n,
        "seed": seed,
    }
    if filas is not None:
        meta["validacion"] = [
            {**f, "pregunta": r.texto, "tipo": r.tipo} for f, r in zip(filas, resp, strict=True)
        ]
    (paths.GOLD / f"{base}_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )
    filas_pred = [
        {
            "modelo": "bt-crystalball",
            "params": str(ctx.params.dict()),
            "torneo": cfg["torneo"],
            "emitida": ctx.fecha,
            "gameid": f"P{r.id}: {etiqueta}",
            "date": pd.NaT,
            "blue": None,
            "red": None,
            "internacional": True,
            "p_blue": float(v),
            "blue_win": None,
        }
        for r in resp
        for etiqueta, v in r.opciones[:3]
    ]
    version = f"crystalball-{ctx.fecha.date()}" + ("-validacion" if val else "")
    B.guardar_predicciones(ctx.con, pd.DataFrame(filas_pred), version=version)
    ctx.con.close()
    print(
        f"\nGuardado en predictions (version {version}) y en gold: {base}.json, "
        f"{base}_sims.parquet y {base}_meta.json"
    )


@app.command()
def picks(
    n: Annotated[int, typer.Option(help="Simulaciones.")] = 20_000,
    descargar: Annotated[bool, typer.Option(help="Refrescar el CSV de 2026 e ingerir.")] = True,
    corte: Annotated[str | None, typer.Option(help="Fecha de emisión (por defecto hoy).")] = None,
    seed: int = 7,
) -> None:
    """Refresca 2026, relanza playin, swiss, bracket y crystalball y escribe docs/PICKS_2026.md."""
    import json

    import pandas as pd

    from lolml import paths
    from lolml.ingest.duck import conectar
    from lolml.picks import generar_md

    if descargar:
        download(year=[2026], force=False)
        ingest()
    hoy = pd.Timestamp(corte) if corte else pd.Timestamp.now().normalize()
    print("\n=== Play-In ===")
    playin(corte=corte, seed=seed)
    print("\n=== Fase suiza ===")
    swiss(n=n, corte=corte, seed=seed)
    print("\n=== Eliminatorias ===")
    bracket(n=n, corte=corte, seed=seed)
    print("\n=== Crystal Ball ===")
    crystalball(n=n, corte=corte, seed=seed)

    con = conectar()
    filas = con.execute(
        "SELECT gameid, p_blue FROM predictions WHERE modelo = 'bt-campeon' AND version = ?",
        [f"playin-{hoy.date()}"],
    ).fetchall()
    datos_hasta = con.execute("SELECT max(date) FROM oe_team").fetchone()[0]
    con.close()
    prob_playin = [(g.split(": ", 1)[1], float(p)) for g, p in filas]
    crystal = json.loads((paths.GOLD / "crystalball_2026.json").read_text(encoding="utf-8"))
    md = generar_md(
        prob_playin,
        crystal,
        {
            "generado": str(hoy.date()),
            "datos_hasta": str(pd.Timestamp(datos_hasta).date()),
            "n": n,
            "seed": seed,
        },
    )
    destino = paths.ROOT / "docs" / "PICKS_2026.md"
    destino.write_text(md, encoding="utf-8")
    print(f"\nEscrito {destino.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    app()


@app.command()
def postmortem(
    config: Annotated[str, typer.Option(help="TOML del post-mortem.")] = (
        "config/postmortem_2026.toml"
    ),
    guardar: Annotated[
        bool,
        typer.Option(help="Escribe data/gold/postmortem_<año>.json y docs/POSTMORTEM_<año>.md."),
    ] = True,
) -> None:
    """Puntúa las predicciones emitidas antes del torneo frente a lo que pasó.

    Solo lee la base y las predicciones guardadas. Escribe data/gold/postmortem_<año>.json
    y docs/POSTMORTEM_<año>.md.
    """
    import json
    import tomllib

    import numpy as np
    import pandas as pd

    from lolml import paths
    from lolml import postmortem as PM
    from lolml.crystalball import preguntas as Q
    from lolml.crystalball import resumen as R
    from lolml.features.elo import ParamsElo
    from lolml.ingest.duck import conectar
    from lolml.models import backtest as B
    from lolml.models import bt as BT
    from lolml.models import evaluacion as V

    cfg = tomllib.loads((paths.ROOT / config).read_text(encoding="utf-8"))
    if not cfg.get("fases"):
        typer.echo(
            f"{config} no tiene [fases]: rellena la fecha de inicio de cada fase con los "
            "datos reales del torneo.",
            err=True,
        )
        raise typer.Exit(1)
    liga, fases, hasta = cfg["liga"], cfg["fases"], cfg["hasta"]
    emision = pd.Timestamp(cfg["emision"])
    anio = emision.year
    desde = pd.Timestamp(min(fases.values()))
    con = conectar(read_only=True)
    partidas = B.cargar_partidas(con)
    datos_hasta = partidas["date"].max()
    if datos_hasta < pd.Timestamp(hasta) - pd.Timedelta(days=1):
        typer.echo(
            f"Aviso: los datos llegan al {datos_hasta.date()}, antes del final ({hasta}). "
            "Refresca con `lolml download --year {anio}` (o --archivo) e `lolml ingest`.",
            err=True,
        )

    # 1. Por partida: modelos congelados en la fecha de emisión
    torneo = B.Torneo(f"{liga} {anio}", liga, anio, emision)
    test = partidas[
        (partidas["league"] == liga) & (partidas["date"] >= desde) & (partidas["date"] < hasta)
    ]
    btoml = tomllib.loads((paths.CONFIG / "bt.toml").read_text(encoding="utf-8"))
    pred = V.predecir_congelado(
        partidas, test, torneo, B.cargar_params_bt(), ParamsElo(**btoml.get("elo_mejor", {}))
    )
    pred["bloque"] = "postmortem"
    por_partida = V.resumen(pred)

    # 2. Series reales por fase
    series = PM.asignar_fases(PM.agrupar_series(test), fases)
    guardadas = con.execute(
        "SELECT version, modelo, gameid, blue, red, p_blue FROM predictions "
        "WHERE emitida = ? AND version LIKE ?",
        [emision, f"%{emision.date()}%"],
    ).df()

    def _de(version_prefijo, modelo):
        g = guardadas[
            guardadas["version"].str.startswith(version_prefijo) & (guardadas["modelo"] == modelo)
        ]
        return g.reset_index(drop=True)

    playin = PM.puntuar_playin(
        _de("playin", "bt-campeon"), _de("playin", "bt-serie"), series[series["fase"] == "playin"]
    )
    suizo = PM.puntuar_suizo(_de("suizo", "bt-suizo"), series[series["fase"] == "suizo"])
    ko = series[series["fase"].isin(["cuartos", "semis", "final"])]
    cuadro = PM.puntuar_cuadro(_de("cuadro", "bt-cuadro"), ko)

    # 3. Crystal Ball: elecciones del JSON de la emisión frente a las respuestas reales
    nombres = _nombres(partidas)
    m = BT.ajustar(partidas, emision, B.cargar_params_bt())
    linaje_de = {nombres.get(k, k): lin for k, lin in m.linaje_actual.items()}
    cb_cfg = tomllib.loads((paths.ROOT / cfg["crystalball"]).read_text(encoding="utf-8"))
    real = R.resumir_real(con, liga, fases, hasta, linaje_de, cfg.get("rol_mvp"))
    resp_real = Q.responder(real, cb_cfg, np.random.default_rng(0))
    elegidas = PM.cargar_crystalball(
        json.loads(
            (paths.GOLD / cfg.get("crystalball_json", f"crystalball_{anio}.json")).read_text(
                encoding="utf-8"
            )
        )
    )
    crystal = [
        {**f, "pregunta": g.texto, "tipo": g.tipo}
        for f, g in zip(Q.puntuar(elegidas, resp_real), elegidas, strict=True)
    ]
    if not cfg.get("rol_mvp"):
        for f in crystal:
            if f["id"] == 13:
                f.update(real="sin dato (rol_mvp)", acierto=None)
    con.close()

    def nombre(k):
        return nombres.get(k, k)

    for d in (playin, cuadro):
        for c in ("ganador", "favorito", "campeon"):
            if c in d:
                d[c] = nombre(d[c])
    if suizo:
        suizo["balance"] = {nombre(k): v for k, v in suizo["balance"].items()}
    salida = {
        "torneo": cfg["torneo"],
        "emision": str(emision.date()),
        "datos_hasta": str(datos_hasta.date()),
        "por_partida": por_partida.drop(columns="bloque").to_dict("records"),
        "playin": playin,
        "suizo": suizo,
        "cuadro": cuadro,
        "crystalball": crystal,
        "series": [
            {
                "fase": f.fase,
                "ganador": nombre(f.ganador),
                "perdedor": nombre(f.perdedor),
                "resultado": "-".join(
                    str(x) for x in sorted((f.victorias_a, f.victorias_b), reverse=True)
                ),
            }
            for f in series.itertuples(index=False)
        ],
    }
    md = PM.generar_md(salida)
    print(md)
    if guardar:
        paths.GOLD.mkdir(parents=True, exist_ok=True)
        (paths.GOLD / f"postmortem_{anio}.json").write_text(
            json.dumps(salida, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
        )
        (paths.ROOT / "docs" / f"POSTMORTEM_{anio}.md").write_text(md, encoding="utf-8")


@app.command()
def parches(
    descargar: Annotated[bool, typer.Option(help="Pide a la wiki las páginas que falten.")] = True,
) -> None:
    """Cambios de campeones por parche (wiki de LoL, V6.1–V26.x) → tabla campeon_parche.

    Escribe data/silver/campeon_parche.parquet, la tabla DuckDB `campeon_parche` y
    data/revision_parches.csv con las clasificaciones dudosas.
    """
    import json

    from lolml import paths
    from lolml.crystalball import efecto_parche as E
    from lolml.ingest import wiki_parches as W
    from lolml.ingest.duck import conectar
    from lolml.ingest.leaguepedia import SinContacto, contacto
    from lolml.transform.parches import campeon_parche

    if descargar:
        try:
            pags = W.descargar(contacto())
        except SinContacto as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(1) from e
    else:
        raiz = paths.RAW / W.FUENTE
        pags = [W.WikiParches._leer(r.read_bytes(), r.stem) for r in sorted(raiz.glob("V*.json"))]
    with conectar(read_only=True) as con:
        worlds = set(E.cargar(con).worlds["patch"]) | {"16.20"}
    cp = campeon_parche(pags, worlds)
    paths.SILVER.mkdir(parents=True, exist_ok=True)
    cp.to_parquet(paths.SILVER / "campeon_parche.parquet", index=False)
    with conectar() as con:
        con.execute(
            "CREATE OR REPLACE TABLE campeon_parche AS SELECT * FROM read_parquet(?)",
            [str(paths.SILVER / "campeon_parche.parquet")],
        )
    dud = cp[cp["dudoso"]].assign(tipo_revisado="")
    dud.to_csv(paths.DATA / "revision_parches.csv", index=False, encoding="utf-8")
    print(
        f"{len(pags)} páginas · {cp['parche'].nunique()} parches · {len(cp)} filas · "
        f"{len(dud)} dudosas → data/revision_parches.csv"
    )
    print(cp.groupby("tipo").size().to_string())
    print(
        json.dumps(
            cp[cp["parche"] == "16.20"].set_index("campeon")["tipo"].to_dict(), ensure_ascii=False
        )
    )


@app.command(name="efecto-parche")
def efecto_parche(
    n_rep: Annotated[int, typer.Option(help="Torneos simulados por Mundial y brazo.")] = 200,
    desde: int = 2016,
    hasta: int = 2025,
) -> None:
    """Backtest del efecto de parche en la presencia, Mundiales `desde`–`hasta`."""
    import json

    import pandas as pd

    from lolml import paths
    from lolml.crystalball import campeones as Ch
    from lolml.crystalball import efecto_parche as E
    from lolml.ingest.duck import conectar

    cfg = __import__("tomllib").loads(
        (paths.CONFIG / "crystalball_2026.toml").read_text(encoding="utf-8")
    )
    pc = Ch.ParamsCampeones(**cfg["modelo"]["campeones"])
    cp = pd.read_parquet(paths.SILVER / "campeon_parche.parquet")
    with conectar(read_only=True) as con:
        d = E.cargar(con)
        df = E.filas(d, cp, vida=pc.vida_media_parches)
        specs = {
            "sin_parche": E.Spec(parche=False),
            "con_parche": E.Spec(parche=True),
        }
        res, coefs = E.backtest_worlds(
            con, d, df, specs, pc, n_rep=n_rep, anios=range(desde, hasta + 1)
        )
    pd.set_option("display.width", 200)
    print(res.to_string(index=False))
    agg = res.groupby("brazo").agg(
        log_loss=("log_loss", "mean"),
        mae=("mae", "mean"),
        mae_top20=("mae_top20", "mean"),
        acierta_top=("acierta_top", "sum"),
        puntos_p14=("puntos_p14", "sum"),
    )
    print(agg.to_string())
    ult = max(k[0] for k in coefs)
    print(json.dumps({k[1]: v for k, v in coefs.items() if k[0] == ult}, indent=1))
    paths.GOLD.mkdir(parents=True, exist_ok=True)
    res.to_csv(paths.GOLD / "efecto_parche_backtest.csv", index=False)
