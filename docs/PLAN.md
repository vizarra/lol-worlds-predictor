# Plan de acción: Machine Learning para el Pick'Em de LoL Esports

Oct 10, 2026 · @Vizarra

## Resumen y objetivos

El sistema estimará, para cada equipo de un torneo internacional, la probabilidad de cada resultado del Pick'Em y elegirá la combinación de picks con más aciertos esperados. Todo se apoya en una base de datos propia con los 10 últimos Mundiales, las ligas de esos años y toda la temporada 2026.

Qué tiene que hacer:

- **Predecir partidas y series**: probabilidad calibrada de que un equipo gane a otro en Bo1, Bo3 y Bo5.
- **Resolver el Pick'Em**: probabilidad de cada récord en la fase suiza (3-0, 3-1, 3-2, 2-3, 1-3, 0-3) y de cada ronda del bracket, más los picks óptimos.
- **Responder estadísticas a demanda**: Barón, dragones, larvas, heraldo, torres, oro y visión por liga, año, equipo, jugador o parche.
- **Mantenerse al día solo**: la base se actualiza tras cada jornada sin trabajo manual.

Cómo se mide el éxito:

- Log loss y Brier score en partidas internacionales mejores que un Elo básico y que elegir por región o seed.
- Calibración: cuando el modelo da un 70 %, el favorito gana cerca del 70 % de las veces.
- Backtest del Pick'Em de los Worlds con fase suiza (desde 2023) por encima de esas mismas heurísticas.

Supuestos: una persona a tiempo parcial, Python y presupuesto casi nulo. Si cambian, cambian los plazos del roadmap.

## Alcance de los datos

Se usan los 10 últimos Mundiales (2016–2025) con las ligas regionales de esos mismos años, más toda la temporada 2026. Los Mundiales pasados enseñan cómo se traduce la forma regional en resultados internacionales; 2026 dice cómo llega cada equipo hoy.

| Bloque | Años | Qué incluye | Para qué sirve |
| --- | --- | --- | --- |
| Temporada actual | 2026 | Las 6 ligas (todas las splits y playoffs), First Stand, MSI, EWC y el Play-In de Worlds | Fuerza actual de cada equipo y nivel de cada liga este año |
| Mundiales anteriores | 2016–2025 | Todas las fases de cada Worlds | Ejemplos de entrenamiento y backtest |
| Ligas de esos años | 2016–2025 | Las ligas de todas las regiones que enviaron equipos a ese Mundial, con sus nombres de entonces | Saber cómo llegaba cada equipo a cada Mundial |
| Otros internacionales | 2016–2025 | MSI, Rift Rivals (2017–2019), First Stand 2025, EWC 2024–2025 | Más partidos entre regiones, el dato más escaso |

Las ligas de años anteriores son imprescindibles, no un extra. Un partido del Mundial 2022 solo enseña algo si el modelo sabe cómo llegaba cada equipo, y eso sale de su liga de 2022. No cuesta trabajo adicional: el CSV anual de Oracle's Elixir trae ligas y Mundial juntos.

Por qué 10 Mundiales y no 5:

- **Más partidos entre regiones**: son el dato más escaso (del orden de un centenar por Mundial) y 10 años duplican la muestra.
- **Cómo varía la distancia entre regiones**: diez temporadas muestran cuánto cambia de un año a otro, y eso fija cuánto fiarse de los internacionales de 2026.
- **Sin arrastrar el pasado**: los años antiguos pesan menos por el decaimiento temporal. Si 2016–2018 no mejoran el log loss en el backtest, se eliminan.

Los internacionales de 2026 son la pieza más valiosa de la temporada. La EWC de julio, por ejemplo, reunió a 16 equipos de las seis regiones, entre ellos más de la mitad de los clasificados para Worlds 2026. ([fuente](https://players.com.ua/en/news/league-of-legends-at-esports-world-cup-2026-format-prize-pool-and-group-schedule/))

El Pick'Em se valida con 2023, 2024 y 2025, los únicos Mundiales con fase suiza. Quedan fuera las ligas de segundo nivel y los torneos de selecciones (Asian Games, Esports Nations Cup), porque enfrentan a combinados nacionales y no a clubes.

## Fuentes de datos

La API oficial de Riot no sirve para partidas profesionales: se juegan en servidores de torneo y esa API solo cubre partidas públicas (soloQ, normales). La base histórica se construye con Oracle's Elixir y Leaguepedia; la API de LoL Esports aporta el calendario y el detalle minuto a minuto. ([fuente](https://github.com/FloPrm/lol_analytics))

| Fuente | Qué aporta | Acceso | Prioridad |
| --- | --- | --- | --- |
| [Oracle's Elixir](https://oracleselixir.com/tools/downloads) | Un CSV por año desde 2014: 12 filas por partida (10 jugadores + 2 equipos) con resultado, picks/bans, Barón, dragones, torres, oro y diferencias a 10/15/20/25 min | Descarga desde Google Drive, gratis con atribución | 1: columna vertebral |
| [Leaguepedia](https://lol.fandom.com/wiki/Special:CargoTables) (API Cargo) | Todas las ligas y torneos, calendario de series (Bo1/Bo3/Bo5), rosters, picks/bans, alias de equipos y jugadores | API MediaWiki `cargoquery`, sin clave, con límites estrictos | 1: series, rosters e identidades |
| [API de LoL Esports](https://vickz84259.github.io/lolesports-api-docs/) (no oficial) | Calendario, resultados al momento y estadísticas por fotogramas de cada partida (oro, Barones, dragones con su minuto) | JSON con la clave pública que usa la web; puede cambiar sin aviso | 2: datos de la temporada en curso y tiempos de objetivos |
| [PandaScore / PandaSkill](https://ieee-dataport.org/node/14569) | 37.388 encuentros de sept. 2019 a sept. 2024, todas las regiones y niveles, con eventos de juego | Con suscripción a IEEE DataPort | 3: validación cruzada y eventos |
| gol.gg y lpl.qq.com | Estadísticas complementarias, sobre todo de la LPL | Scraping HTML / JSON de la web | 3: rellenar huecos de China |
| API de Riot + Data Dragon | SoloQ de los jugadores pro (forma, pool de campeones) y datos estáticos de campeones por parche | Clave de desarrollador gratuita | 3: features de jugador y campeones |
| [GRID](https://grid.gg/plans/) | Datos oficiales en directo de Riot, fotograma a fotograma | Solo planes comerciales con precio a medida | Fuera de alcance salvo patrocinio |

Oracle's Elixir advierte que las estadísticas son propiedad de Riot y su uso debe seguir los términos de Riot. Leaguepedia es CC BY-SA: hay que atribuirla al reutilizar sus datos. ([fuente](https://raw.githubusercontent.com/machina-sports/sports-skills/HEAD/skills/esports/SKILL.md))

## Cobertura por región y torneos

En 2026 hay seis ligas de primer nivel: LCK, LPL, LEC, LCS, CBLOL y LCP. El histórico mezcla nombres antiguos, así que cada partida se etiqueta con una región estable además de la liga original. ([fuente](https://lolesports.com/en-US/news/lcs-and-cblol-return))

| Región estable | Liga en 2026 | Nombres anteriores en los datos | Nota para el modelo |
| --- | --- | --- | --- |
| Corea | LCK | OGN Champions | Datos completos en todas las fuentes |
| China | LPL | — | Datos de Tencent, no de Riot: formato distinto y columnas incompletas |
| EMEA | LEC | EU LCS (2013–2018) | Las ERL (LFL, Prime League, Superliga…) alimentan rosters |
| Norteamérica | LCS | NA LCS, LTA Norte (2025) | Vuelve como liga independiente en 2026 |
| Brasil | CBLOL | LTA Sur (2025) | Vuelve como liga independiente en 2026 |
| Asia-Pacífico | LCP (desde 2025) | LMS, PCS, VCS, LJL | Fusión de Taiwán/Sudeste Asiático, Vietnam y Japón |
| Latinoamérica | Absorbida | LLA (2019–2024), LTA (2025) | Sus equipos compiten en LCS (Norte y Centroamérica) o CBLOL (Sudamérica) |
| Regiones menores | — | TCL (Turquía), LCL (CEI), OPL/LCO (Oceanía) | Solo en los Play-Ins de Mundiales antiguos |

Los torneos internacionales son los únicos que comparan regiones: Worlds, MSI, First Stand (desde 2025) y la Esports World Cup (desde 2024). Son pocas series al año, así que pesan mucho en el modelo y se descargan todas sin excepción.

Las ligas de segundo nivel (LCK CL, LDL, ERL, NACL, Circuito Desafiante) no entran en el Pick'Em, pero sí en el historial de cada jugador. La LPL y la LDL requieren una ruta propia: no se juegan en servidores de Riot y su detalle sale de lpl.qq.com. ([fuente](https://github.com/FloPrm/lol_analytics))

## Arquitectura y stack

Recomiendo un almacén local y ligero: Python para extraer, Parquet para guardar y DuckDB para consultar. PostgreSQL solo entra si hay que servir un dashboard en línea.

El volumen no justifica más: PandaScore registra 37.388 encuentros profesionales entre 2019 y 2024, de todas las regiones y niveles. Cabe en un portátil, y la decisión es reversible: DuckDB exporta a PostgreSQL en una tarde.

&#91;embedded content: Arquitectura · 4 fuentes, 4 capas de datos, modelo y simulador\]

Cada capa se regenera desde la anterior; solo `raw` exige volver a internet. El dashboard de estadísticas lee de `silver` y `gold`.

| Capa | Herramienta | Por qué |
| --- | --- | --- |
| Lenguaje | Python 3.12 | Ecosistema de datos y ML más completo |
| Descarga | httpx + tenacity | Timeouts, reintentos con espera exponencial |
| HTML | selectolax o BeautifulSoup; Playwright solo si la página necesita JavaScript | Lo más simple que funcione |
| Almacén | Parquet por fuente y año | Columnar, barato y fácil de versionar |
| Consultas | DuckDB (dbt-duckdb opcional) | SQL rápido sobre Parquet sin servidor |
| Validación | pandera | Contrato de esquema por tabla: falla antes de entrenar con basura |
| Base servida | PostgreSQL (opcional) | Solo para dashboard o app en línea |
| Orquestación | Makefile + cron; Prefect si crece | Empezar sin infraestructura |
| Modelos | scikit-learn, LightGBM; PyMC opcional | Ratings, gradient boosting y versión bayesiana |
| Experimentos | MLflow | Cada modelo con sus métricas y los datos que usó |
| Dashboard | Streamlit + Plotly | Estadísticas a demanda sin frontend propio |
| Calidad | pytest, ruff, GitHub Actions | Tests y linter en cada cambio |

La carpeta `raw` es inmutable: guarda cada respuesta tal cual llega. Así cualquier transformación se rehace sin volver a scrapear.

```text
lol-pickem/
├── data/
│   ├── raw/        # CSV y JSON tal cual, nunca se editan
│   ├── bronze/     # Parquet tipado por fuente
│   ├── silver/     # modelo canónico unificado
│   └── gold/       # features y tablas de entrenamiento
├── src/lolml/
│   ├── ingest/     # oracles_elixir, leaguepedia, lolesports, lpl, riot
│   ├── transform/  # normalización e identidades
│   ├── features/   # ratings y métricas móviles
│   ├── models/     # entrenar, calibrar, predecir
│   └── sim/        # series, fase suiza, bracket, optimizador de picks
├── sql/            # esquema y consultas de estadísticas
├── app/            # dashboard Streamlit
├── tests/
└── Makefile        # make ingest | features | train | simulate
```

## Extracción de datos, fuente por fuente

Se descarga de lo más barato y completo a lo más frágil: Oracle's Elixir, Leaguepedia, API de LoL Esports y, al final, la LPL. Cada paso deja datos útiles aunque el siguiente se retrase.

### 1. Oracle's Elixir (día 1)

Descarga los CSV de 2016 a 2026 en `data/raw/oracles_elixir/` y vuelve a bajar el del año en curso cada día. Las columnas cambian entre años (objetivos nuevos, métricas añadidas), por eso se unen por nombre.

```python
import duckdb

con = duckdb.connect("data/lol.duckdb")
con.execute("""
    CREATE OR REPLACE TABLE oe AS
    SELECT * FROM read_csv_auto('data/raw/oracles_elixir/*.csv',
                                union_by_name = true, filename = true)
""")
# 2 filas de equipo + 10 de jugador por partida
con.execute("CREATE OR REPLACE TABLE oe_team AS SELECT * FROM oe WHERE position = 'team'")
con.execute("CREATE OR REPLACE TABLE oe_player AS SELECT * FROM oe WHERE position <> 'team'")
con.execute("COPY oe TO 'data/bronze/oe.parquet' (FORMAT parquet)")
```

### 2. Leaguepedia (días 2–5)

De aquí salen las series (Bo1/Bo3/Bo5), los rosters y los alias. Tablas clave: `Tournaments`, `MatchSchedule`, `ScoreboardGames`, `ScoreboardPlayers`, `PicksAndBansS7`, `TournamentRosters`, `TeamRedirects` y `PlayerRedirects`.

El límite de peticiones es estricto y llega como error dentro de una respuesta HTTP 200. Consulta torneo a torneo, evita `order_by` (suele disparar el límite) y ordena tú los datos. ([fuente](https://raw.githubusercontent.com/machina-sports/sports-skills/HEAD/skills/esports/SKILL.md))

```python
import hashlib, json, pathlib, time
import requests

API = "https://lol.fandom.com/api.php"
HEADERS = {"User-Agent": "lol-pickem/0.1 (tu-correo@ejemplo.com)"}
RAW = pathlib.Path("data/raw/leaguepedia")

def cargo(tables, fields, where="", join_on="", page=500, pausa=3.0):
    """Pagina una consulta Cargo y guarda cada respuesta en raw/."""
    offset = 0
    while True:
        params = {"action": "cargoquery", "format": "json", "tables": tables,
                  "fields": fields, "where": where, "join_on": join_on,
                  "limit": page, "offset": offset}
        clave = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()
        cache = RAW / f"{clave}.json"
        if cache.exists():
            data = json.loads(cache.read_text())
        else:
            for intento in range(6):
                r = requests.get(API, params=params, headers=HEADERS, timeout=60)
                r.raise_for_status()
                data = r.json()
                if "error" not in data:  # el límite llega como error en un HTTP 200
                    break
                time.sleep(pausa * 2 ** intento)
            else:
                raise RuntimeError(data["error"])
            RAW.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(data))
            time.sleep(pausa)
        filas = [x["title"] for x in data.get("cargoquery", [])]
        yield from filas
        if len(filas) < page:
            return
        offset += page

series_worlds_2025 = list(cargo(
    tables="MatchSchedule=MS",
    fields="MS.Team1, MS.Team2, MS.Winner, MS.BestOf, MS.DateTime_UTC, MS.OverviewPage",
    where="MS.OverviewPage LIKE '2025 Season World Championship%'",
))
```

Primero lista todos los torneos con `Tournaments` y guarda sus `OverviewPage`. Luego recorre esa lista con la función anterior, tabla por tabla. Cargo devuelve los nombres de campo con espacios en vez de guiones bajos: normalízalos al cargar.

Limita la descarga a las ligas que enviaron equipos a algún Mundial y a los torneos internacionales, de 2016 a 2026. Son una fracción de todos los torneos, y el límite de peticiones lo agradece.

### 3. API de LoL Esports (días 5–7)

No es oficial: es la API que usa lolesports.com, con una clave pública visible en la propia web. Sirve para el calendario y resultados del torneo en curso, y para el detalle por fotogramas de cada partida. ([documentación comunitaria](https://vickz84259.github.io/lolesports-api-docs/))

- `esports-api.lolesports.com/persisted/gw/getLeagues`, `getTournamentsForLeague`, `getSchedule` (paginado) y `getEventDetails` (ids de las partidas de una serie).
- `feed.lolesports.com/livestats/v1/window/{gameId}`: oro, kills, torres, dragones y Barones por equipo, en ventanas que se avanzan con `startingTime`.
- El minuto de cada Barón sale de detectar el fotograma en que sube su contador. Ninguna otra fuente gratuita da esos tiempos.

Comprueba el día 5 que siga funcionando. Si cambió, las herramientas de desarrollador del navegador en lolesports.com muestran las llamadas actuales.

### 4. LPL (días 7–9, prioridad baja)

Oracle's Elixir ya trae resultados y picks/bans de la LPL; lo que falta es el detalle fino. Leaguepedia guarda el enlace de lpl.qq.com de cada partida, y esa página llama a una API JSON con un token visible. Solo una parte de sus endpoints responde con ese token. ([fuente](https://github.com/FloPrm/lol_analytics))

### 5. API de Riot y Data Dragon (opcional)

Data Dragon da campeones e ítems por parche desde `ddragon.leagueoflegends.com/api/versions.json`. La API de Riot, con clave de desarrollador gratuita, da el soloQ de los jugadores pro: forma reciente y pool de campeones. No hace falta para la primera versión.

### Reglas para todo el scraping

- **Caché primero**: nada se pide dos veces; `raw` guarda cada respuesta.
- **Ritmo amable**: una petición cada 2–3 s en webs comunitarias y respeto a robots.txt.
- **Identifícate**: User-Agent con un correo de contacto.
- **Incremental**: tras la carga histórica, solo se baja lo posterior a la última fecha guardada.
- **Conteos de control**: partidas por liga y año en cada fuente, para ver huecos de inmediato.

## Modelo de datos e identidades

La base canónica tiene tres niveles (serie, partida y participación) más tablas de alias que unifican equipos y jugadores entre fuentes y años. Sin esas tablas, el mismo equipo aparece como tres equipos distintos y el modelo aprende ruido.

| Tabla | Una fila por | Columnas clave |
| --- | --- | --- |
| `leagues` | Liga | league\_id, nombre, región estable, nivel (1 o 2) |
| `tournaments` | Torneo o fase | tournament\_id, league\_id, año, split, fase, es\_internacional, formato |
| `teams`, `team_aliases` | Equipo; alias por fuente | team\_id; alias, fuente, válido desde/hasta |
| `players`, `player_aliases` | Jugador; alias por fuente | player\_id; alias, fuente, válido desde/hasta |
| `rosters` | Jugador en un equipo y periodo | team\_id, player\_id, rol, desde, hasta |
| `series` | Serie | series\_id, tournament\_id, fecha, equipo A, equipo B, best\_of, ganador, marcador |
| `games` | Partida | game\_id, series\_id, nº en la serie, fecha, parche, equipo azul, equipo rojo, ganador, duración |
| `game_sources` | Id externo de una partida | game\_id, fuente, id en la fuente |
| `team_game_stats` | Equipo en una partida | lado, resultado, kills, torres, dragones, larvas, heraldo, Barones, primer Barón, oro y diferencia de oro a 15 min |
| `player_game_stats` | Jugador en una partida | rol, campeón, KDA, CS, oro, daño, visión |
| `picks_bans` | Acción del draft | orden, pick o ban, campeón, equipo |
| `objective_events` | Objetivo conseguido | tipo, equipo, minuto (de la API de LoL Esports) |
| `champions` | Campeón y parche | champion\_id, parche, nombre, clases |
| `predictions` | Predicción emitida | versión del modelo, series\_id, probabilidad, fecha de emisión |

Resolución de identidades, en este orden:

1. Leaguepedia es la maestra: `TeamRedirects` y `PlayerRedirects` llevan cada nombre histórico a su página canónica.
2. Los ids de Oracle's Elixir (`teamid`, `playerid`) son la segunda clave.
3. Lo que quede se empareja con similitud de texto (rapidfuzz) más liga y fecha. Las correcciones manuales viven en `overrides.csv`, versionado en git.
4. Las partidas se cruzan entre fuentes por fecha, equipos y número de partida dentro de la serie.

Tests que bloquean la carga si fallan: cada partida tiene 2 equipos y 10 jugadores, y el marcador de cada serie coincide con sus partidas.

Para el modelo, la fuerza la llevan los jugadores, no la marca. Un roster nuevo o una plaza vendida deben reiniciar en parte el rating del equipo.

## Estadísticas: Barón, dragones y el resto

Cada estadística que pidas es una consulta SQL sobre las filas de equipo y jugador. Un dashboard en Streamlit las expone con filtros de liga, año, equipo y parche.

```sql
-- Control de Barón por equipo en 2026 (mínimo 10 partidas)
SELECT teamname, league,
       COUNT(*) AS partidas,
       ROUND(100.0 * SUM(barons) / NULLIF(SUM(barons) + SUM(opp_barons), 0), 1) AS control_baron_pct,
       ROUND(100.0 * AVG(firstbaron), 1) AS primer_baron_pct
FROM oe_team
WHERE year = 2026
GROUP BY teamname, league
HAVING COUNT(*) >= 10
ORDER BY control_baron_pct DESC;

-- ¿Cuánto vale el primer Barón? Winrate de quien lo consigue, por liga y año
SELECT league, year,
       ROUND(100.0 * AVG(result), 1) AS winrate_con_primer_baron,
       COUNT(*) AS partidas
FROM oe_team
WHERE firstbaron = 1
GROUP BY league, year
ORDER BY year DESC, league;
```

Disponible desde el día 1 con Oracle's Elixir: primera sangre, primer dragón y por tipo, Elder, heraldo, larvas, primer Barón y Barones, torres, inhibidores, diferencias de oro/XP/CS a 10–25 min, daño por minuto, visión, duración y winrate por lado. En la LPL algunos campos vienen vacíos: filtra por la columna `datacompleteness`.

Con la API de LoL Esports se añade el minuto de cada objetivo (por ejemplo, minuto medio del primer Barón). Con `picks_bans`, presencia y winrate de cada campeón por parche.

Estas mismas tasas sirven para Crystal Ball, el juego de predicción de estadísticas de LoL Esports (KDA, dragones Elder, primeras sangres…). Tasa por partida × partidas esperadas de cada equipo según el simulador = predicción del total. ([fuente](https://grid.gg/resources/newsroom/how-riot-games-and-grid-powered-fan-favourite-lol-esports-crystal-ball-with-official-data/))

## Features sin fuga de información

Cada feature de una partida se calcula solo con partidas anteriores a su fecha. Las estadísticas de la propia partida (oro a 15, Barones) nunca entran como features: solo su media de partidas previas.

| Familia | Ejemplos | Nota |
| --- | --- | --- |
| Fuerza | Rating del equipo, su incertidumbre, nivel de su liga | La más predictiva con diferencia |
| Forma | Winrate en las últimas 10 partidas, media exponencial reciente | Capta rachas y cambios de meta |
| Estilo | Medias móviles de diferencia de oro a 15, control de Barón y dragones, larvas, kills por minuto, duración | Siempre como diferencia A − B |
| Contexto | Lado, formato (Bo1/Bo3/Bo5), fase, días de descanso, partidas jugadas en el parche actual | El lado azul suele tener ventaja |
| Plantilla | Cambios de roster recientes, partidas del roster actual juntos, experiencia internacional | Clave entre splits |
| Draft | Fuerza de los campeones en el parche, profundidad del pool de cada jugador | Fearless Draft es permanente en Worlds 2026, así que el pool pesa más en Bo3/Bo5 |

El draft no se conoce al rellenar el Pick'Em, así que esa familia es para una segunda fase de predicción en vivo. ([fuente sobre Fearless](https://rft.gg/news/league-of-legends-worlds-2026-the-complete-guide))

```python
# Media móvil SOLO con partidas previas: shift(1) antes de promediar
df = df.sort_values(["date", "game_in_series"])
g = df.groupby("team_id")
df["gd15_prev"] = g["golddiffat15"].transform(lambda s: s.shift(1).ewm(halflife=10).mean())
df["winrate10_prev"] = g["result"].transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
```

Cada partida entra al modelo como diferencias A − B más el lado como variable. Así el modelo es simétrico y no depende de qué equipo se lista primero.

## Modelos predictivos

Tres modelos en escalera: Elo como línea base, Bradley–Terry con nivel por liga como modelo principal y LightGBM con features solo si mejora la calibración en internacionales. El reto no es el volumen de datos, sino comparar regiones que casi nunca se enfrentan.

### 1. Elo (línea base)

Un rating por equipo actualizado partida a partida, con ventaja de lado azul y regresión a la media entre splits. Un equipo nuevo empieza en la media de su liga. K, la ventaja azul y la regresión se ajustan en el backtest.

```python
def elo(ra, rb, gana_a, k=24.0, ventaja_azul=0.0):
    """Actualiza tras una partida; ventaja_azul se suma al equipo A si juega en azul."""
    ea = 1 / (1 + 10 ** ((rb - ra - ventaja_azul) / 400))
    delta = k * ((1.0 if gana_a else 0.0) - ea)
    return ra + delta, rb - delta
```

### 2. Bradley–Terry con nivel por liga (modelo principal)

La fuerza de un equipo es su nivel dentro de la liga (θ) más el nivel de su liga (λ). Las ligas solo se comparan a través de partidos internacionales; un equipo con pocos internacionales hereda el nivel de su liga.

```latex
\log\frac{P(A \text{ gana})}{1 - P(A \text{ gana})} = (\theta_A - \theta_B) + (\lambda_{\ell(A)} - \lambda_{\ell(B)}) + \beta \cdot \text{azul}_A
```

Se ajusta como una regresión logística sin intercepto, con penalización L2 y pesos que decaen con la antigüedad de cada partida. La penalización empuja las diferencias comunes de una liga hacia λ, que es justo lo deseado.

```python
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression

def disenar(partidas, equipos, ligas):
    """partidas: dicts con team_a, team_b, liga_a, liga_b, azul_a, gana_a, peso."""
    ie = {t: i for i, t in enumerate(equipos)}
    il = {l: len(equipos) + i for i, l in enumerate(ligas)}
    lado = len(equipos) + len(ligas)
    f, c, v = [], [], []
    for r, p in enumerate(partidas):
        f += [r, r]; c += [ie[p["team_a"]], ie[p["team_b"]]]; v += [1, -1]
        if p["liga_a"] != p["liga_b"]:  # solo los internacionales informan del nivel de liga
            f += [r, r]; c += [il[p["liga_a"]], il[p["liga_b"]]]; v += [1, -1]
        f.append(r); c.append(lado); v.append(1 if p["azul_a"] else -1)
    X = sparse.csr_matrix((v, (f, c)), shape=(len(partidas), lado + 1))
    y = np.array([p["gana_a"] for p in partidas])
    w = np.array([p["peso"] for p in partidas])  # p. ej. 0.5 ** (dias / vida_media)
    return X, y, w

X, y, w = disenar(partidas, equipos, ligas)
bt = LogisticRegression(C=1.0, fit_intercept=False, max_iter=5000).fit(X, y, sample_weight=w)
```

La vida media de los pesos (entre 90 y 180 días es un punto de partida), C y un peso extra para internacionales se eligen en el backtest. Si quieres incertidumbre explícita por equipo, la misma fórmula se ajusta en PyMC.

### 3. LightGBM (opcional)

Usa las features de la sección anterior más la diferencia de rating, y se calibra con regresión isotónica sobre un bloque temporal posterior. Solo se queda si mejora el log loss del Bradley–Terry en internacionales; si mejora poco, se promedian ambos.

### 4. De partida a serie

Con p = probabilidad de ganar una partida, y suponiendo partidas independientes:

```latex
P_{\text{Bo3}} = p^2(3 - 2p) \qquad P_{\text{Bo5}} = p^3(10 - 15p + 6p^2)
```

Un 60 % por partida es un 65 % en Bo3 y un 68 % en Bo5. Por eso los Bo1 de la fase suiza son los cruces con más sorpresas.

### 5. Cómo entran los Mundiales pasados

La capa final del modelo se entrena solo con partidos internacionales, que son los que se parecen a Worlds. Para cada temporada de 2016 a 2025 se toma una foto de cada equipo justo antes de su Mundial y se compara con cómo le fue.

1. Calcula la fuerza de cada equipo con los datos de ese año anteriores al inicio del Mundial: su liga, MSI y el resto de internacionales.
2. Para cada partido de ese Mundial, construye las features con esa foto: diferencia de fuerza, nivel de las ligas, seed, formato (Bo1/Bo3/Bo5) y estilo de juego.
3. Entrena con todas las temporadas, con más peso a las recientes. Así aprende, por ejemplo, cuánto se traduce el dominio en una liga en victorias fuera de ella.
4. Para 2026, la foto sale de las ligas de 2026, First Stand, MSI, EWC y el Play-In; el modelo aplica lo aprendido.

Solo entran features que existen en todos los años: resultados, oro, torres, dragones, Barones y heraldos. Objetivos recientes como las larvas o Atakhan no existen en los años antiguos y se quedan fuera de esta capa.

## Simulación y optimización del Pick'Em

El Pick'Em se resuelve simulando el torneo completo decenas de miles de veces con las reglas oficiales. Las frecuencias resultantes son las probabilidades de cada pick, y un optimizador elige la combinación con más aciertos esperados.

Reglas de la fase suiza de Worlds 2026 que el simulador reproduce ([fuente oficial](https://lolesports.com/en-US/news/worlds-2026-primer)):

- 16 equipos, 5 rondas: con 3 victorias se clasifica, con 3 derrotas queda eliminado. Partidas en Bo1 y Bo3.
- Ronda 1 por sorteo el 18 de octubre: bombo 1 contra bombo 4 y bombo 2 contra bombo 3, sin cruces de la misma región.
- Rondas 2 a 5: rival al azar con el mismo récord, sin revanchas; desde la ronda 2 sí puede haber cruces de la misma región.
- Cuartos (Bo5): los dos 3-0 se cruzan con dos de los 3-2; los otros cuatro, entre sí por sorteo.

```python
import random
from collections import Counter, defaultdict

def p_serie(p, bo):
    return {1: p, 3: p * p * (3 - 2 * p), 5: p**3 * (10 - 15 * p + 6 * p * p)}[bo]

def bo_suizo(w, l):
    # Bo3 cuando el cruce decide clasificación o eliminación; confirma en el reglamento
    return 3 if (w == 2 or l == 2) else 1

def emparejar(grupo, jugados, rng, intentos=200):
    for _ in range(intentos):
        rng.shuffle(grupo)
        pares = list(zip(grupo[::2], grupo[1::2]))
        if all(frozenset(par) not in jugados for par in pares):
            return pares
    return pares  # muy raro: se acepta una revancha

def simular_suizo(ronda1, p_partida, n=100_000, seed=7):
    """ronda1: los 8 cruces del sorteo oficial. p_partida(a, b): prob. de que a gane UNA partida."""
    rng = random.Random(seed)
    equipos = [t for par in ronda1 for t in par]
    conteo = defaultdict(Counter)
    for _ in range(n):
        rec = {t: [0, 0] for t in equipos}
        jugados, pares = set(), list(ronda1)
        while pares:
            for a, b in pares:
                jugados.add(frozenset((a, b)))
                w, l = rec[a]
                gana_a = rng.random() < p_serie(p_partida(a, b), bo_suizo(w, l))
                ganador, perdedor = (a, b) if gana_a else (b, a)
                rec[ganador][0] += 1
                rec[perdedor][1] += 1
            grupos = defaultdict(list)
            for t, (w, l) in rec.items():
                if w < 3 and l < 3:
                    grupos[(w, l)].append(t)
            pares = [par for g in grupos.values() for par in emparejar(g, jugados, rng)]
        for t, (w, l) in rec.items():
            conteo[t][f"{w}-{l}"] += 1
    return {t: {k: v / n for k, v in c.items()} for t, c in conteo.items()}
```

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

def optimizar_picks(probs, cupos):
    """cupos según las reglas que muestre el Pick'Em, p. ej. {'3-0': 2, '0-3': 2, 'avanza': 5}."""
    def p(t, cat):
        d = probs[t]
        if cat == "avanza":  # ajústalo si el Pick'Em cuenta un 3-0 como 'avanza'
            return d.get("3-1", 0) + d.get("3-2", 0)
        return d.get(cat, 0)
    equipos = list(probs)
    huecos = [cat for cat, k in cupos.items() for _ in range(k)]
    M = np.array([[p(t, cat) for cat in huecos] for t in equipos])
    fil, col = linear_sum_assignment(M, maximize=True)  # cada equipo, como mucho un hueco
    return sorted((huecos[j], equipos[i], round(float(M[i, j]), 3)) for i, j in zip(fil, col))
```

Tres ajustes que marcan la diferencia:

- **Incertidumbre**: en cada iteración se perturba la fuerza de cada equipo según su incertidumbre. Sin esto el simulador es demasiado confiado con equipos de pocas partidas internacionales.
- **Umbrales de premio**: si las recompensas dependen de llegar a X aciertos, se guardan los torneos simulados y se elige el conjunto con más probabilidad de llegar a X, no solo con más aciertos esperados.
- **Velocidad**: precalcula una matriz de probabilidades por pareja; con 20.000 iteraciones se itera rápido y con 100.000 se decide.

El Play-In (4 equipos, doble eliminación en Bo5) y las eliminatorias usan la misma `p_serie` con Bo5 sobre el cuadro ya sorteado.

## Crystal Ball

La Crystal Ball de Worlds 2026 (cierra hacia el 15 de octubre) tiene 18 preguntas. Se responden
con el mismo torneo simulado que el Pick'Em: Play-In → fase suiza → eliminatorias, con las mismas
simulaciones y semilla que `swiss` y `bracket`, jugado ahora partida a partida.
Comando: `uv run lolml crystalball` (configuración en `config/crystalball_2026.toml`).

**Puntuación.** Preguntas de ranking (6, 7, 8, 12, 14, 15, 16): cada candidato puntúa 50/20/10 si
acaba 1.º/2.º/3.º y se elige el que maximiza 50·P(1.º) + 20·P(2.º) + 10·P(3.º). El resto (sí/no,
valor o cara a cara como la P4, de 100 pts): la opción más probable. Los rankings se eligen entre
todos los jugadores, campeones o equipos.

**Motor** (`src/lolml/crystalball/`):

- `motor.py`: el ganador de cada serie lo decide el simulador como siempre; con un generador aparte
  se sortea el marcador condicionado a ese ganador, P(j | gana) ∝ C(k−1+j, j)·(1−p)^j, y el orden
  de las partidas. `swiss` y `bracket` no cambian ni un decimal.
- `jugadores.py`: plantillas = titulares de la última partida de cada equipo en OE. Tasas de la
  temporada (año natural), separadas en victorias y derrotas, con vida media de 90 días y encogidas
  hacia la media del rol: kills y súbditos por *minuto efectivo* d₀·(d/d₀)^γ (en 2026 el ganador
  mata 0,17/min en partidas de ≤25 min y 0,09/min en las de >45: γ = 0,15 en victorias y 1,85 en
  derrotas), daño por minuto, cuota de muertes y asistencias sobre las kills ajenas. Kills con
  binomial negativa por rol (MV); las muertes de un equipo son las kills del rival; asistencias
  binomiales (participación ≤ 1). Con todo ello, las colas reales de 2026 cuadran (≥15 kills en
  una partida: 2,0 % simulado frente a 1,9 % real; ≥450 CS: 2,9 % frente a 3,1 %).
- `duracion.py`: log(minutos) = a + b·Δ + c·Δ² + residuo real, con Δ = fuerza BT del ganador −
  la del perdedor (logits, con el nivel de liga). Sin fuga: el Δ de cada partida real sale de un BT
  ajustado el día 1 de su mes. Datos: la temporada del corte y los internacionales de los 3 años
  anteriores (3.564 partidas para 2026). Cada torneo simulado lleva además un desplazamiento común
  (efecto de torneo, σ = 0,021 en log) estimado de la dispersión entre eventos reales.
- `internacionales.py`: el evento real es el último bloque de fechas sin huecos de más de 10 días
  y con algún cruce entre linajes (OE mete clasificatorios en «WLDs 2025» y «EWC 2026»). P9 y P10
  usan la tasa por partida de esos eventos (2023–2026: 13 de 791 partidas con alguien ≥15 kills y
  13 con ≥450 CS) con previa de Jeffreys: P = 1 − B(k+½, n−k+½+N)/B(k+½, n−k+½).
- `campeones.py`: picks y bans de la temporada en primer nivel e internacionales, con peso
  0,5^(distancia al parche del torneo / 3). En 2025–26 todo el primer nivel es Fearless (0 campeones
  repetidos por serie frente al 44 % de 2024), así que se simula Fearless dentro de cada serie:
  10 bans y 10 picks sin repetición con pesos tasa^τ; el winrate encogido inclina el bando. Hay
  dos τ, uno para las Bo1 (en una partida suelta se va a lo seguro) y otro para las partidas de
  series, calibrados con los campeones distintos de todos los internacionales Fearless anteriores
  al corte (7 en 2025–2026: τ_Bo1 = 2,2, τ_serie = 1,2). Dejando uno fuera: sesgo −1,3 y error 4,0
  campeones (con un solo τ, 7,8). A cada torneo simulado se le suma el error de calibración
  (σ = 4,1) antes de repartir por tramos.
- `resumen.py` y `preguntas.py`: un resumen por torneo (simulado o real) y las 18 preguntas como
  funciones sobre él. El torneo real de la validación pasa por el mismo código.
- MVP de la final (P13): frecuencia histórica suavizada del rol de los MVP de las finales
  2014–2025 (Leaguepedia, corregido y completado con Hotspawn, WeCoach, esports.gg e Inven Global)
  × peso del rol en el equipo campeón de cada simulación.

**Validación.** `uv run lolml crystalball --config config/validacion/crystalball_2025.toml` aplica
el método a Worlds 2025 con datos hasta el 14-oct-2025 (ronda 1 suiza real, Play-In de una serie,
τ calibrado con FST, MSI y EWC 2025, tasas de P9/P10 con los internacionales 2022–2025) y lo
puntúa contra lo que pasó.

## Evaluación y backtesting

Cada modelo se evalúa como si viviera en el pasado: entrenado solo con datos anteriores a cada torneo internacional y puntuado en ese torneo. Es la única forma honesta de saber cuánto acertará en Worlds.

1. Para cada torneo internacional desde 2017 (Worlds, MSI, First Stand, EWC), entrena con todo lo anterior a su fecha de inicio.
2. Predice todas sus series y guarda cada predicción en `predictions`, con su fecha de emisión.
3. Simula los Worlds 2023, 2024 y 2025 con los cruces reales de la ronda 1 y cuenta los aciertos de los picks óptimos.
4. Compara contra tres líneas base: 50 %, "gana el de mejor bombo y región" y Elo simple.

| Métrica | Qué mide | Para aprobar |
| --- | --- | --- |
| Log loss | Calidad de las probabilidades (métrica principal) | Menor que Elo simple en internacionales |
| Brier score | Error cuadrático de las probabilidades | Menor que Elo simple |
| Curva de calibración | Si un 70 % se cumple un 70 % de las veces | Cerca de la diagonal en 5 tramos |
| Aciertos de Pick'Em | Picks correctos en Worlds 2023–2025 | Más que la regla del bombo |
| Precisión | Porcentaje de ganadores acertados | Solo informativa |

Tres ediciones con fase suiza son muy pocas para decidir solo con ellas. Las decisiones se toman con el log loss de todas las series internacionales; el backtest del Pick'Em confirma.

Durante Worlds 2026, cada predicción queda registrada antes del partido. Al final del torneo tendrás una evaluación en vivo sin posibilidad de trampa.

## Roadmap

Dos carriles: una vía rápida con una entrega antes de cada cierre del Pick'Em de Worlds 2026 (15 y 23 de octubre, 3 de noviembre) y el sistema completo en 8 semanas tras la final del 14 de noviembre. Las predicciones del Play-In se abren hoy y la fase suiza tiene picks del 18 al 23 de octubre. ([fuente oficial](https://lolesports.com/en-US/news/worlds-2026-primer))

&#91;embedded content: Roadmap · vía rápida para Worlds 2026 y sistema completo en 4 fases\]

Los rombos del carril inferior son condiciones de paso: no se modela sin identidades limpias y no se adopta un modelo que no supere a Elo. El sistema completo queda listo para First Stand y MSI 2027.

## Riesgos, calidad de datos y términos de uso

El mayor riesgo técnico es la fuga de información; el mayor riesgo práctico, depender de APIs no oficiales. Ambos tienen mitigación barata si se plantea desde el primer día.

| Riesgo | Impacto | Mitigación |
| --- | --- | --- |
| Fuga de información | Backtest brillante que falla en vivo | `shift(1)`, cortes por fecha y un test que lo comprueba |
| La API de LoL Esports cambia o cierra | Sin calendario ni fotogramas | Leaguepedia de respaldo; `raw` en caché; tests de formato |
| Límites de Leaguepedia | Descargas lentas o bloqueos | Caché, ritmo lento, consultas por torneo, sin `order_by` |
| Datos incompletos de la LPL | Features sesgadas para equipos chinos | El modelo principal usa solo columnas presentes en todas las regiones |
| Pocos partidos internacionales | Nivel de liga inestable | Regularización, decaimiento temporal e incertidumbre en la simulación |
| Cambios de meta y formato | El pasado se parece menos al presente | Más peso a lo reciente; reentrenar antes de cada fase |
| Cambios de roster | El rating de la marca engaña | Reinicio parcial del rating; rating por jugador en la v2 |

Términos de uso: mantén el proyecto personal y no comercial, atribuye a Oracle's Elixir y Leaguepedia (CC BY-SA) y no redistribuyas los datos en bruto. Las estadísticas son propiedad de Riot. Si algún día lo monetizas, los datos oficiales en vivo se licencian con GRID en planes comerciales. ([fuente](https://grid.gg/plans/))

## Primeros pasos

La primera semana apunta a la vía rápida: probabilidades para el Play-In antes del 15 de octubre y para la fase suiza antes del 23.

- [ ] Revisar en [lolesports.com/pickems](http://lolesports.com/pickems) las categorías y la puntuación exactas, y ajustar `cupos` del optimizador.
- [ ] Crear el repositorio con la estructura de carpetas, Python 3.12 y el Makefile.
- [ ] Descargar los CSV de Oracle's Elixir de 2016 a 2026 y cargarlos en DuckDB.
- [ ] Contar partidas por liga y año para detectar huecos.
- [ ] Implementar Elo y ajustarlo con las partidas de 2024 a 2026.
- [ ] Simular el Play-In con el sorteo del 10 de octubre y enviar los picks antes del 15.
- [ ] Escribir el cliente de Leaguepedia con caché y bajar las series de 2026 y de todos los internacionales.
- [ ] Ajustar el Bradley–Terry con nivel por liga y compararlo con Elo en Worlds 2023–2025.
- [ ] El 18 de octubre, cargar el sorteo de la ronda 1 y ejecutar simulador y optimizador.
- [ ] Enviar los picks de la fase suiza antes del primer partido del 23 de octubre.

## Inventario de datos

Esta tabla es el control de lo que hay en la base: cada fila es un bloque de descarga con su estado. Los estados son Pendiente, Descargado (está en `raw`) y Validado (conteos y tests correctos).

| Bloque | Ligas o torneos | Años | Partidas | Estado |
| --- | --- | --- | --- | --- |
| Ligas 2026 | LCK, LPL, LEC, LCS, CBLOL, LCP | 2026 | — | Pendiente |
| Internacionales 2026 | First Stand, MSI, EWC, Play-In de Worlds | 2026 | — | Pendiente |
| Mundiales | Worlds, todas las fases | 2016–2025 | — | Pendiente |
| Otros internacionales | MSI (sin 2020), Rift Rivals (2017–2019), First Stand (2025), EWC (2024–2025) | 2016–2025 | — | Pendiente |
| Corea | LCK | 2016–2025 | — | Pendiente |
| China | LPL | 2016–2025 | — | Pendiente |
| EMEA | EU LCS (2016–2018), LEC (2019–2025) | 2016–2025 | — | Pendiente |
| Norteamérica | NA LCS (2016–2018), LCS (2019–2024), LTA Norte (2025) | 2016–2025 | — | Pendiente |
| Brasil | CBLOL (2016–2024), LTA Sur (2025) | 2016–2025 | — | Pendiente |
| Asia-Pacífico | LMS (2016–2019), PCS (2020–2024), VCS, LJL, LCP (2025) | 2016–2025 | — | Pendiente |
| Latinoamérica | LLN y CLS (2016–2018), LLA (2019–2024) | 2016–2024 | — | Pendiente |
| Regiones menores | TCL, LCL, OPL/LCO | Años con equipo en Worlds | — | Pendiente |

La columna Partidas se rellena con esta consulta. La primera ejecución también muestra cómo se llama cada liga en los datos, que no siempre coincide con su nombre comercial.

```sql
-- Partidas por liga y año, y cuántas tienen datos completos
SELECT year, league,
       COUNT(DISTINCT gameid) AS partidas,
       COUNT(DISTINCT CASE WHEN datacompleteness = 'complete' THEN gameid END) AS completas
FROM oe
WHERE year >= 2016
GROUP BY year, league
ORDER BY year, partidas DESC;
```

Copia esos códigos de liga en una lista fija dentro del proyecto y filtra siempre con ella. Así todos los scripts usan exactamente el mismo conjunto de datos.

Cada archivo que entra en `raw` deja además una fila en una tabla `descargas`: fuente, URL, fecha, huella SHA-256 y número de filas. Con eso sabes qué versión de cada CSV usó cada modelo.

## Fuentes

- [Worlds 2026 Primer](https://lolesports.com/en-US/news/worlds-2026-primer) — LoL Esports (formato, bombos y fechas del Pick'Em)
- [LCS and CBLOL Return!](https://lolesports.com/en-US/news/lcs-and-cblol-return) — LoL Esports (ligas de 2026)
- [Worlds 2026: Riot confirms full schedule, seeded pools and Fan Fest](https://rft.gg/news/worlds-2026-riot-confirms-full-schedule-seeded-pools-and-fan-fest) — RFT.GG
- [Worlds 2026: The Complete World Championship Guide](https://rft.gg/news/league-of-legends-worlds-2026-the-complete-guide) — RFT.GG (Fearless Draft)
- [lol\_analytics](https://github.com/FloPrm/lol_analytics) — catálogo de fuentes de datos de LoL (datos de torneo, LPL, GRID)
- [Unofficial Lolesports API](https://vickz84259.github.io/lolesports-api-docs/) — documentación comunitaria de endpoints
- [Notas sobre Leaguepedia Cargo](https://raw.githubusercontent.com/machina-sports/sports-skills/HEAD/skills/esports/SKILL.md) — límites de peticiones y licencia CC BY-SA
- [League of Legends Esports Player Game Data (2019–2024)](https://ieee-dataport.org/documents/league-legends-esports-player-game-data-2019-2024) — IEEE DataPort / PandaScore
- [GRID powers Riot's LoL Esports Crystal Ball](https://grid.gg/resources/newsroom/how-riot-games-and-grid-powered-fan-favourite-lol-esports-crystal-ball-with-official-data/) — GRID
- [Plans & Pricing](https://grid.gg/plans/) — GRID (acceso comercial a datos oficiales)
- [Descargas de Oracle's Elixir](https://oracleselixir.com/tools/downloads)
- [League of Legends at Esports World Cup 2026: Format, Prize Pool, and Group Schedule](https://players.com.ua/en/news/league-of-legends-at-esports-world-cup-2026-format-prize-pool-and-group-schedule/) — Players (equipos de la EWC 2026)
