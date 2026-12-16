# lol-worlds-predictor

> [!IMPORTANT]
> **Proyecto de fans, personal y no comercial.** No está afiliado a Riot Games ni respaldado por Riot Games. *lol-worlds-predictor isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc.*
>
> No es una herramienta de apuestas: está pensada para el **Pick'Em** de lolesports, un juego gratuito de predicciones.

Predice partidas y series internacionales de **League of Legends** y elige los picks del **Pick'Em de Worlds**: Play-In, fase suiza, eliminatorias y las 18 preguntas de la *Crystal Ball*. Paquete y comando: `lolml`.

- **Modelo:** Bradley–Terry con un nivel propio para cada liga ("linaje": LCK, LPL, LEC…), ajustado con 10 temporadas de partidas profesionales (Oracle's Elixir, 2016–2026).
- **Simulación:** Monte Carlo del torneo completo (doble eliminación del Play-In, fase suiza con su emparejamiento y cuadro de eliminatorias) para obtener probabilidades por equipo, y un optimizador que elige los picks con más aciertos esperados.
- **Evaluación sin fuga:** cada torneo se predice solo con partidas anteriores a su inicio, igual que cuando se rellena el Pick'Em. Los hiperparámetros se eligen con 2017–2022 y se evalúa en 2023–2025 sin tocarlos.

## Resultados

Backtest *walk-forward* en los torneos internacionales de 2023–2025 (Mundiales, MSI, EWC y First Stand): **532 partidas y 219 series** entre equipos de regiones distintas, que son las difíciles de predecir.

![Log loss y acierto por partida y por serie de los tres modelos](docs/img/comparacion.png)

| Modelo | Log loss | Brier | Acierto por partida | Acierto por serie |
|---|---|---|---|---|
| **Bradley–Terry por liga** | **0,625** | **0,217** | **65,4 %** | **72,1 %** |
| Gana la región más fuerte | 0,661 | 0,234 | 63,9 % | 69,9 % |
| Elo congelado al inicio del torneo | 0,702 | 0,253 | 55,6 % | 58,9 % |
| Moneda al aire (p = 0,5) | 0,693 | 0,250 | — | — |

**Cómo leerlo, sin adornos:**

- La línea base honesta es **"gana la región más fuerte"**: ordena las ligas por su historial internacional de los 3 años previos y apuesta siempre por la mejor, con la probabilidad con la que esa regla ha acertado. En internacionales, LCK y LPL ganan casi siempre, así que esa regla ya acierta el 63,9 %.
- El BT **acierta 1,5 puntos más** por partida (2,2 por serie) que esa regla. Donde más gana es en **log loss** (0,625 frente a 0,661): sus probabilidades se acercan más a la realidad, que es lo que importa para elegir picks con valor esperado.
- El Elo clásico, congelado al inicio del torneo, **es peor que la moneda en log loss**: no sabe comparar ligas que apenas se cruzan. Para eso existe el nivel por linaje del BT.
- En los tramos altos, el BT **se pasa algo de confiado**: cuando da más del 80 % al favorito, este gana alrededor del 76–83 %.

![Calibración: probabilidad prevista del favorito frente a su frecuencia real](docs/img/calibracion.png)

Las cifras se reproducen con `uv run lolml evaluar` y los gráficos con `uv run lolml informe`.

### Worlds 2026: la prueba en vivo

Las predicciones se emitieron el **11 de octubre de 2026**, antes del torneo, y están en [`docs/PICKS_2026.md`](docs/PICKS_2026.md).

> [!NOTE]
> **La comparación con lo que pasó está pendiente de los datos.** El CSV de 2026 de Oracle's Elixir con el torneo completo aún no se ha podido descargar. El código ya está hecho (`uv run lolml postmortem`, ensayado con Worlds 2025) y el análisis se añadirá en `docs/POSTMORTEM_2026.md` en un commit aparte.
>
> Ya se sabe que **Bilibili Gaming ganó a Gen.G 3-1 en la final** (14-nov-2026). El modelo daba como favorito a Gen.G (30,2 % de ser campeón) y a BLG un 13,5 % (4.º de la lista).

## Cómo funciona

1. **Datos:** los CSV anuales de Oracle's Elixir se descargan a `data/raw/` (inmutable, con sha256 y registro de cada descarga) y se cargan en DuckDB y Parquet.
2. **Linajes:** cada equipo se asigna a la liga doméstica de primer nivel en la que más juega ese año (sucesiones como EU LCS → LEC incluidas). Una partida es internacional si enfrenta a linajes distintos.
3. **Bradley–Terry:** regresión logística con una fuerza por equipo, un nivel por linaje y la ventaja del lado azul. Las partidas pesan menos cuanto más antiguas (vida media de 730 días) y las internacionales pesan ×10, porque son las únicas que informan del nivel de cada liga. La incertidumbre sale de una aproximación de Laplace.
4. **Simulación:** 20.000 torneos simulados con fuerzas muestreadas de esa incertidumbre. De ahí salen P(campeón), P(3-0), P(avanzar)… y los picks.
5. **Crystal Ball:** modelos aparte para jugadores (kills, KDA, daño), campeones (presencia por parche) y duración de partida, simulados sobre los mismos torneos.

Las decisiones de diseño, y por qué se tomaron, están en [`docs/PLAN.md`](docs/PLAN.md) y [`docs/ESTADO.md`](docs/ESTADO.md).

## Instalación y uso

Requiere [uv](https://docs.astral.sh/uv/) y Python 3.12 o 3.13 (uv lo instala si hace falta).

```bash
git clone https://github.com/vizarra/lol-worlds-predictor.git
cd lol-worlds-predictor
uv sync
uv run pytest            # sin datos, los tests que necesitan la base se saltan
```

### Datos

```bash
uv run lolml download    # CSV de Oracle's Elixir 2016–2026 (unos 800 MB)
uv run lolml ingest      # carga en DuckDB (data/lol.duckdb) y Parquet
```

La descarga usa la carpeta pública de Google Drive de Oracle's Elixir. Si Drive corta la descarga ("Too many users have viewed or downloaded this file recently"), baja el CSV desde el navegador e instálalo con las mismas reglas:

```bash
uv run lolml download --archivo ~/Downloads/2026_LoL_esports_match_data_from_OraclesElixir.csv
```

Los comandos que piden datos a Leaguepedia o a la wiki de LoL (`lolml parches`) necesitan un contacto para el User-Agent, en la variable de entorno `LOLML_CONTACTO` (un email o una URL). Sin ella no se pide nada.

### Comandos

| Comando | Qué hace |
|---|---|
| `lolml evaluar` | Backtest con los hiperparámetros guardados frente a las líneas base, por partida y por serie, más la calibración |
| `lolml informe` | Gráficos de `docs/img/` a partir de lo anterior |
| `lolml backtest` | Búsqueda de hiperparámetros con 2017–2022 (reescribe `config/bt.toml`) |
| `lolml bt` | Ajusta el BT hasta hoy y muestra el ranking de equipos y ligas |
| `lolml playin` · `swiss` · `bracket` | Simulan cada fase y eligen los picks (configuración en `config/*_2026.toml`) |
| `lolml crystalball` | Las 18 preguntas de la Crystal Ball; con `--config config/validacion/crystalball_2025.toml`, la validación en Worlds 2025 |
| `lolml picks` | Refresca los datos, relanza todo y escribe `docs/PICKS_2026.md` |
| `lolml postmortem` | Puntúa las predicciones emitidas antes del torneo frente al resultado real |
| `lolml elo` · `inventory` · `parches` · `efecto-parche` | Elo por partida, inventario de datos, notas de parche y su efecto (experimento) |

## Datos y atribución

- **[Oracle's Elixir](https://oracleselixir.com/)**: estadísticas de partidas profesionales. Según Oracle's Elixir, los datos son propiedad de Riot Games y su uso debe seguir los términos de Riot.
- **[Leaguepedia](https://lol.fandom.com/)** (CC BY-SA): MVP de las finales anteriores, para la Crystal Ball. El cliente de su API está hecho, pero el modelo no lo usa.
- **[Wiki de League of Legends](https://wiki.leagueoflegends.com/)** (CC BY-SA): notas de parche, para el experimento del efecto de parche.

El repositorio **no redistribuye datos**: `data/` está en `.gitignore` salvo el registro de descargas, el inventario y las excepciones del Elo, que son ficheros propios. Todo lo demás se descarga y se regenera con los comandos de arriba.

## Límites conocidos

- Solo usa el resultado de las partidas y estadísticas de equipo y jugador. No sabe nada de fichajes a mitad de temporada, del parche del torneo más allá de la presencia de campeones, ni de la forma del día.
- Un Mundial son unas pocas decenas de partidas internacionales: un buen o mal resultado en un torneo dice poco. La medida fiable es el backtest de tres años.
- La LPL se juega fuera de los servidores de Riot y sus datos en Oracle's Elixir son menos completos.
- Algunas preguntas de la Crystal Ball son casi una moneda al aire; las elecciones con empate práctico se marcan en `docs/PICKS_2026.md`.
- El efecto de parche en la presencia de campeones se midió y **no mejora** en Mundiales: se deja documentado como experimento y no se usa.

## Ideas futuras

Modelar la serie entera en lugar de partidas independientes (con el *Fearless Draft* las partidas de una serie no lo son), añadir el calendario y los resultados en directo de la API de LoL Esports y una ruta propia para los datos de la LPL.

## Estructura

```
config/        parámetros versionados (ligas, hiperparámetros, formato de cada fase)
src/lolml/
  ingest/      descargas (Oracle's Elixir, Leaguepedia, wiki) e ingesta en DuckDB
  transform/   linajes, calidad de datos y notas de parche
  features/    Elo
  models/      Bradley–Terry, backtest y evaluación
  sim/         Play-In, fase suiza y eliminatorias
  crystalball/ jugadores, campeones, duración y las 18 preguntas
  postmortem.py, informe.py, picks.py, cli.py
tests/         311 tests (los que necesitan la base se saltan sin ella)
docs/          plan, estado, picks, post-mortem y gráficos
```

## English summary

**lol-worlds-predictor** predicts international League of Legends matches and fills in the lolesports **Worlds Pick'Em**: Play-In, Swiss stage, knockout bracket and the 18 *Crystal Ball* questions. It fits a **Bradley–Terry model with a strength term per league lineage**, trained on ten seasons of pro matches from Oracle's Elixir, then runs Monte Carlo simulations of the whole tournament and picks the answers with the highest expected score.

Leak-free walk-forward backtest on 2023–2025 international events (532 cross-region games, 219 series): **65.4 % game accuracy and 72.1 % series accuracy, log loss 0.625**. The honest baseline, "the stronger region wins", reaches 63.9 % / 69.9 % (log loss 0.661), and a frozen Elo reaches 55.6 % (log loss 0.702, worse than a coin flip). The model's edge is mostly in better-calibrated probabilities rather than in raw accuracy. Worlds 2026 predictions were published before the event (`docs/PICKS_2026.md`); scoring them against the real results is pending the 2026 data and will be added in `docs/POSTMORTEM_2026.md`.

Python 3.12 · uv · DuckDB · pandas · scikit-learn · typer · pytest. Fan project, not affiliated with Riot Games; not a betting tool. Code under the MIT license; data belongs to its sources and is not redistributed.

## Licencia

Código bajo licencia [MIT](LICENSE). Los datos no forman parte del repositorio y se rigen por las condiciones de sus fuentes.
