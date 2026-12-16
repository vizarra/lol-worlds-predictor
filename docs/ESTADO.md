# Estado del proyecto

Última actualización: 2026-12-16 (cierre V1 en la rama `v1-cierre`; plan y casillas en `V1.md`). Fuente de verdad del diseño: `docs/PLAN.md`.
Este archivo recoge **qué hay hecho, qué se decidió y qué falta**. Léelo al empezar cada sesión.

## 1. Qué está hecho

### Sesión 1 — datos y Elo
| Commit | Contenido |
|---|---|
| `e7e447e` | Base: uv, Python ≥3.12,<3.14, CLI `lolml`, estructura de carpetas, `CLAUDE.md` |
| `9b9b4cf` | Descarga reproducible de Oracle's Elixir 2016–2026 (gdown) + registro `data/descargas.csv` |
| `d54f44f` | Ingesta en DuckDB (`oe`, `oe_team`, `oe_player`, `descargas`), Parquet en `data/bronze/`, inventario |
| `b39f5f0` | Elo por partida, `p_serie`, lista fija de ligas `config/ligas.toml` |

### Sesión 2 — modelo, Play-In y fase suiza
| Commit | Contenido |
|---|---|
| `d6e016f` | Linaje de liga por equipo y temporada; partida internacional = linajes distintos |
| `04698da` | Bradley–Terry con nivel por linaje, pesos con decaimiento, covarianza de Laplace |
| `b6b8e7b` | Backtest walk-forward, tabla `predictions`, comandos `backtest` y `bt` |
| `83a4e38` | Play-In 2026: doble eliminación Bo5 exacta con incertidumbre |
| `eed3df4` | Simulador de la fase suiza y optimizador de picks |
| `56b172d` | Comandos de la sesión 2 en `CLAUDE.md` |

### Sesión 3 — eliminatorias
| Commit | Contenido |
|---|---|
| `0ea67fe` | `sim/bracket.py`: sorteo de cuartos, Bo5, optimizador sobre los 128 cuadros coherentes |
| `dff11aa` | CLI con salida UTF-8 al redirigir (antes `swiss > archivo` fallaba sin guardar); `_preparar_suizo` compartido |
| `201bd48` | Comando `bracket` y `config/bracket_2026.toml` |
| `0e5cd1a` | Cliente Cargo de Leaguepedia (caché en raw, reanudable, ritmo amable). **En pausa** tras el cliente |
| `6ca5d96` | Registro de series en Play-In, suiza y cuadro (sin cambiar resultados); Play-In de una serie |
| `ebf7d69`…`169a73e` | Crystal Ball: motor de partidas, modelo de jugadores y de campeones |
| `f8f8a63` | Crystal Ball: resumen, 18 preguntas, comando `crystalball`, validación 2025 |
| `d9a868c` | Comparación con mínimo de partidas (P6–P8) y docs |
| `88f3cf4` | Correcciones: P4 cara a cara, P9/P10 con internacionales, duración por fuerza BT, dos τ, MVP con fuentes |

### Sesión 4 — cierre V1 (2026-12-16, rama `v1-cierre`)
| Commit | Contenido |
|---|---|
| `113718d` | `V1.md`: plan de cierre y decisiones (post-mortem solo con predicciones guardadas, repo público nuevo `lol-worlds-predictor` con un commit, sin `revision_parches.csv`, gráficos con matplotlib) |
| `88c06d4` | Contacto del User-Agent desde `LOLML_CONTACTO`; el email sale de `config/leaguepedia.toml` |
| `5dbd76f` | `lolml download --archivo` para instalar un CSV bajado a mano (Drive corta gdown) |
| `22d0aa3` | Fuera `app/` y `sql/` vacíos |
| `f4ffb6a` | `lolml evaluar`: línea base "gana la región más fuerte", acierto por serie y calibración |
| `75337b9` | `lolml informe`: gráficos del README (`docs/img/`) |
| `7614f3b` | `lolml postmortem`: predicciones emitidas antes del torneo frente al resultado real; ensayo con Worlds 2025 |
| `7637c9c` | README (ES + resumen EN), LICENSE MIT, CI (ruff + pytest sin datos), versión 1.0.0 |

### Comandos que funcionan
```
uv sync
uv run lolml download               # CSV que falten (2016–2026)
uv run lolml download --year 2026   # refresca 2026; si cambió, archiva la versión previa en _historial/
uv run lolml ingest                 # DuckDB + bronze
uv run lolml inventory              # data/inventario.csv
uv run lolml elo                    # Elo + log loss por temporada
uv run lolml backtest               # walk-forward; reescribe config/bt.toml
uv run lolml evaluar                # backtest vs líneas base (solo lee); data/gold/evaluacion_*
uv run lolml informe                # docs/img/*.png
uv run lolml postmortem             # Worlds 2026 real vs predicciones del 11-oct (config/postmortem_2026.toml)
uv run lolml download --archivo <csv>   # CSV de OE bajado a mano
uv run lolml bt                     # BT hasta hoy + top 2026
uv run lolml playin                 # Play-In (config/playin_2026.toml)
uv run lolml swiss                  # fase suiza + picks (config/suizo_2026.toml)
uv run lolml bracket               # eliminatorias + cuadro óptimo (config/bracket_2026.toml); --no-guardar para pruebas
uv run lolml crystalball           # 18 preguntas de la Crystal Ball (config/crystalball_2026.toml)
uv run lolml crystalball --config config/validacion/crystalball_2025.toml   # validación
uv run lolml parches                # notas de parche de la wiki → campeon_parche (requiere LOLML_CONTACTO)
uv run lolml efecto-parche          # backtest del efecto de parche en Mundiales 2016–2025
uv run pytest                       # 311 tests; sin data/lol.duckdb pasan 297 y se saltan 14
```
Si `uv` no está en el PATH (instalado con winget), abrir una terminal nueva.

## 2. Decisiones y por qué

**Torneos en los ratings** (`config/ligas.toml`, con rangos de años sobre el `year` de OE):
- *Primer nivel*: LCK, LPL, EU LCS/LEC, NA LCS/LCS, LTA N/S/LTA (2025), CBLOL, LCP (2025+),
  LMS, PCS (2020–24), GPL (2016–18), VCS y LJL (≤2024), LLN, CLS, LLA, TCL, LCL, OPL/LCO.
  Los «LEC»/«LCS» de 2016–18 son las Regional Finals y entran.
- *Internacionales*: WLDs, MSI, First Stand, EWC, MSC 2020, IWCI 2016, IEM 2016–17.
- *Fuera*: segundo nivel (cierran sistemas e inflan ratings), copas nacionales (KeSPA, Demacia:
  mezclan niveles), torneos de selecciones y códigos sin identificar (AC, ASCI, ASI, CCWS, DCGI,
  IC, WLRQ, WSCI, Riot 2020). PCS/VCS/LJL desde 2025 son ligas de acceso bajo la LCP.
- *Rift Rivals* no está en OE: declarado en la lista, se traerá de Leaguepedia.
- Los clasificatorios «2027» jugados en sept.–oct. 2026 (CBLOL/LCS de ascenso) quedan fuera por el
  rango de años; correcto, son equipos de segundo nivel.

**Temporada = año natural** para la regresión a la media del Elo y para la ventaja azul:
KeSPA y Demacia (diciembre) están excluidas, así que el 1-ene nunca corta una competición incluida.
El `year` de OE se mantiene como etiqueta para inventario y estadísticas.

**Ventaja del lado azul**: estimada con el winrate azul de las temporadas *anteriores* (sin fuga).

**Linajes** (columna `linaje`): el nivel de liga del BT va por linaje, no por región amplia.
LMS+PCS = PCS; VCS, LJL y GPL propios; **LCP es linaje nuevo, sin heredar la PCS**;
EU LCS→LEC; NA LCS y LTA N→LCS; LTA S→CBLOL; OPL→LCO. La región de un equipo es su liga doméstica
más jugada ese año natural, nunca el código del torneo («WLDs 2026» = 12 partidas LPL vs LPL).

**Bradley–Terry** (`config/bt.toml`): vida media 730 días, C = 0,1, peso internacional ×10.
Elegidos con los internacionales 2017–2022; evaluados en 2023–2025 sin tocarlos.
180/365/730 días empatan casi (0,5846–0,5848); 730 es el borde de la rejilla.
Incertidumbre: Laplace sobre el vector completo (θ equipos + λ linajes), muestreado conjuntamente.

**Comparación con Elo**: congelado al inicio de cada torneo, igual que el BT y que el Pick'Em.

**Eliminatorias** (`config/bracket_2026.toml`): sin cuartos oficiales, el cuadro se sortea en cada
simulación a partir de la fase suiza (mismas simulaciones y semilla que `swiss`). Confirmado: los dos
3-0 contra dos de los tres 3-2, el resto por sorteo. Sin confirmar, como parámetros: `mitades_opuestas`
(por defecto sí) y `misma_region` (por defecto se permite). Picks: el cuadro se rellena entero antes de
cuartos, así que se elige por fuerza bruta entre los 128 cuadros coherentes, con puntos por ronda
configurables (por defecto 1-1-1). Si hay empate, gana el de más aciertos esperados.

**Play-In, formato A**: doble eliminación con gran final (ganador superior vs ganador inferior),
sin reinicio del cuadro. El formato B (ganador de la final superior clasifica) solo como comprobación.

## 3. Resultados clave

**Backtest** (solo partidas entre linajes distintos):

| Bloque | Modelo | n | Log loss | Brier | Precisión |
|---|---|---|---|---|---|
| Prueba 2023–25 | **BT** | 532 | **0,625** | **0,217** | **65,4 %** |
| Prueba 2023–25 | Elo congelado (K=16, α=0,1) | 532 | 0,702 | 0,253 | 55,6 % |
| Prueba 2023–25 | 50 % | 532 | 0,693 | 0,250 | — |
| Ajuste 2017–22 | BT | 1126 | 0,585 | 0,200 | 68,7 % |

Con `lolml evaluar` (16-dic), línea base honesta y acierto por serie en la prueba 2023–25:
"gana la región más fuerte" (ranking de linajes por winrate internacional de los 3 años
previos) da log loss 0,661, Brier 0,234 y 63,9 % por partida; por serie (219), BT 72,1 %,
región 69,9 %, Elo 58,9 %. El BT gana sobre todo en log loss. Calibración: por encima del
80 % el BT se pasa algo (0,84 → 0,76; 0,92 → 0,83 con solo 18 partidas).

Punto débil: First Stand 2025 (log loss 0,82), primer torneo de LCP/LTA sin internacionales previos.

**Top 20 BT 2026** (corte 2026-10-05, fuerza en logits): 1 Gen.G 2,53 · 2 T1 2,39 · 3 BLG 2,24 ·
4 HLE 2,24 · 5 DK 2,05 · 6 AL 2,03 · 7 KT 1,94 · 8 JDG 1,88 · 9 TES 1,65 · 10 WBG 1,64 ·
11 LNG 1,64 · 12 IG 1,62 · 13 NIP 1,62 · 14 EDG 1,48 · 15 G2 1,43 · 16 BNK FEARX 1,43 · 17 WE 1,34 ·
18 DRX 1,30 · 19 NS 1,26 · 20 OMG 1,21. Sin equipos de regiones pequeñas (en el Elo, Misa Esports
de la TCL era 3.º). λ: LCK +1,56, LPL +1,40, LEC +0,54, LCS +0,50, LCP −0,23, CBLOL −0,32, TCL −0,43.

**Play-In** (emisión 2026-10-11; sorteo FURIA–MVK y C9–KC):

| P(gana el Play-In) | Formato A (principal) | Formato B (comprobación) |
|---|---|---|
| Karmine Corp | **57,6 %** | 52,6 % |
| Cloud9 | 29,7 % | 27,8 % |
| MVK Esports | 9,3 % | 12,9 % |
| FURIA | 3,5 % | 6,7 % |

R1: KC 63,4 % vs C9; MVK 54,3 % vs FURIA. El favorito no cambia entre formatos.
Aún no incluye la final del CBLOL (LOS 3-2 FURIA, 10-oct), ausente en OE.

**Fase suiza provisional** (sorteo de ronda 1 simulado; regla Bo3 del plan; cupos supuestos):
3-0 Gen.G y T1 · 0-3 LØS y Team Secret Whales · avanzan BLG, HLE, DK, AL y TES.
Aciertos esperados 4,2 de 9.

**Eliminatorias provisionales** (cuadro simulado desde la fase suiza; P(campeón)): Gen.G 30,2 % ·
T1 20,4 % · HLE 14,5 % · BLG 13,5 % · DK 7,9 % · AL 7,6 % · IG 2,2 % · TES 2,0 % · G2 0,7 %.

## Crystal Ball

Comando: `uv run lolml crystalball` (emisión 2026-10-11, 20.000 simulaciones, ~1,5 min). Resultado
completo en `data/gold/crystalball_2026.json` y en `predictions` (version `crystalball-2026-10-11`).
Mismos torneos simulados que `swiss` y `bracket` (comprobado: P(cuartos) y P(campeón) idénticas).
~103 partidas por torneo simulado (91–115). Versión con las correcciones del 11-oct (`88f3cf4`).

| # | Pregunta | Elección | P o puntos esperados | Alternativas |
|---|---|---|---|---|
| 1 | Regiones en eliminatorias | **4** | 46,8 % | 3 (41,9 %) · 5+ (8,5 %) |
| 2 | Algún equipo LCS en eliminatorias | **Sí** | 55,0 % | No (45,0 %) |
| 3 | HLE o T1 acaba mejor | **T1** | 54,0 % | HLE (43,0 %); empate 3,0 % |
| 4 | Peyz o Gumayusi, más kills (cara a cara, 100 pts) | **Peyz** | 68,2 % | Gumayusi 30,9 % (78 frente a 56 kills de media) |
| 5 | Faker llega a 700 kills | **No** | 97,0 % | media 48 kills en el torneo; necesita 84 |
| 6 | Mejor KDA | **Zeka** | 13,5 pts | Knight 9,1 · Peyz 5,0 |
| 7 | Más daño por partida | **Peyz** | 12,1 pts | Caliste 7,2 · Viper 7,1 |
| 8 | Más participación en kills | **Vulcan** | 9,8 pts | Meiko 7,2 · JoJo 5,0 |
| 9 | Alguien ≥15 kills en una partida | **No** (fijada) | — | casi una moneda al aire: los modelos dan P(Sí) entre 43 % y 64 % |
| 10 | Alguien ≥450 CS en una partida | **Sí** | 81,0 % | tasa 13/791; solo Worlds: 5/303 (→ 80 %) |
| 11 | Antes o después del minuto 32 | **Después** | 80,3 % | Antes 17,5 %; 44,7 % de partidas cortas previstas (efecto Worlds +3,6 %) |
| 12 | Gana la partida más corta | **Gen.G** | 9,6 pts | Karmine Corp 9,0 · T1 8,7 (casi empate) |
| 13 | Rol del MVP de la final | **Jungla** | 23,3 % | Calle central 23,3 % · Calle superior 23,2 % (triple empate) |
| 14 | Más presencia | **Cassiopeia** | 30,2 pts | Nocturne 29,4 · Orianna 16,0 |
| 15 | Mejor winrate (≥5) | **Xayah** | 4,6 pts | Cassiopeia 3,7 · Twisted Fate 3,3 |
| 16 | Más muertes medias (≥5) | **Camille** | 11,3 pts | Nautilus 6,9 · Rell 4,3 |
| 17 | Teemo | **«Falso. Nunca.»** | ~100 % | 2 picks en todo 2026 |
| 18 | Campeones distintos | **105-109** | 34,5 % | 100-104 (32,7 %) · 110-114 (15,1 %); media 105 |

P6–P8 sin mínimo de partidas (decisión 5: B); con mínimo 5 la elección no cambia en ninguna.

Correcciones del 11-oct (respecto a la primera versión):
- **P4** es un cara a cara (100 pts), no un ranking.
- **P10** (y datos de la P9): tasa por partida de los internacionales 2023–2026 (WLDs, MSI, EWC, FST), con el
  evento real = último bloque de fechas (fuera clasificatorios: 12 partidas LPL en «WLDs 2025»,
  181 de abril–junio en «EWC 2026»). Partidas con algún jugador ≥15 kills / ≥450 CS:
  MSI 2023 2/0 · WLDs 2023 0/2 · MSI 2024 2/2 · EWC 2024 0/0 · WLDs 2024 0/1 · FST 2025 2/0 ·
  MSI 2025 1/1 · EWC 2025 1/1 · WLDs 2025 0/2 · FST 2026 0/1 · MSI 2026 2/2 · EWC 2026 3/1.
  Total 13/791 y 13/791. Ojo: en Worlds 2023–2025 nadie llegó a 15 kills (0/303).
- **Duración** (P11, P12 y todo lo que depende de los minutos): log(min) = 3,475 − 0,038·Δ −
  0,010·Δ² + residuo real, Δ = fuerza BT del ganador − perdedor, walk-forward (BT del día 1 de
  cada mes), con la temporada 2026 y los internacionales 2023–2026 (3.564 partidas); efecto de
  torneo σ = 0,021. Bien calibrado en la liga 2026 (51,5 % de partidas < 32 min previsto, 51,0 %
  real); por evento internacional se desvía ±9 puntos, casi todo azar.
- **P18**: Worlds 2025 = **95** campeones en 84 partidas, con el Play-In (T1–IG, 4 partidas, que
  no añadió ninguno: 95 también sin él). El 101 que se citó antes incluía el clasificatorio LPL.
  Un solo τ sobreestimaba la variedad en formatos con muchas Bo1; ahora hay dos τ (Bo1 2,2;
  series 1,2) calibrados con los 7 internacionales Fearless 2025–2026. Dejando uno fuera: sesgo
  −1,3, error 4,0 campeones (antes 7,8); se suma σ = 4,1 de calibración a cada torneo simulado.
  En 2026 la media es 105: 105-109 y 100-104 quedan casi empatadas.
- **Duración con efecto Worlds**: % de partidas < 32 min en 2023/2024/2025: Worlds 62/48/49 %
  frente a MSI 65/67/53 %, EWC –/58/67 % y FST 2025 66 %. A igual Δ y año, Worlds dura un 3,6 %
  más (±1,3 %); se añade con su incertidumbre por torneo simulado. Efectos por año: 2023 −6,5 %,
  2024 −1,9 %, 2025 −1,0 % respecto a 2026.
- **P13**: MVP de las finales 2014–2025 con fuentes: 2017 = **Ruler** (ADC; Leaguepedia decía
  Ambition) y 2022 = **Kingen** (top; Hotspawn, WeCoach y esports.gg; confirmado por el usuario).
  Frecuencias: top 3, jungla 3, mid 3, ADC 2, apoyo 1 → triple empate. Con 2022 = Zeka saldría
  **Calle central** (29,1 %).
- **P9, decisión final: «No», fijada a mano** (`respuesta_fija` en el TOML). Los modelos discrepan:
  Poisson por evento con efecto Worlds y año, 43 % de Sí (IC90 13–80 %, muy sensible a la previa);
  máximo de kills por partida (3 + NB con Worlds, año y Δ del BT), 64 % (IC90 41–85 %), pero ese
  modelo sobreestima la cola en Worlds (1,8 partidas ≥15 previstas en 2023–2025 frente a 0 reales).
  En Worlds 2023–2025 nadie llegó a 15 kills (0/303); en el resto de internacionales, 13/488.
  Es casi una moneda al aire; no se sigue modelando.

**Validación en Worlds 2025** (`--config config/validacion/crystalball_2025.toml`, datos hasta el
14-oct-2025; rehecha el 14-oct-2026 con el orden fijo de las consultas): **11 de 18** y 180 puntos
en las 7 de ranking. Aciertos: 1, 2, 4, 6, 7, 9, 10, 11, 16, 17 y **18** (97,8 de media → «0-99»;
real 95). La P4 equivalente (Gumayusi–Ruler) es un 50 %: antes se falló y ahora se acierta, solo
por azar. Fallos: 3, 5, 8, 12 (Gen.G 3.ª: 10 pts), 13, 14 (Azir 2.º: 20 pts), 15. La tabla por
pregunta queda en `data/gold/crystalball_validacion_meta.json` (clave `validacion`).

**Reproducibilidad** (14-oct): cuatro consultas de DuckDB sin `ORDER BY` (`PARTIDAS_SQL`, jugadores,
picks y bans) devolvían las filas en otro orden en cada proceso. Las elecciones no cambiaban, pero
las cifras se movían unas décimas con la misma semilla. Con el orden fijo, dos ejecuciones dan
una salida idéntica. `PICKS_2026.md` se regeneró con `lolml picks --no-descargar --corte 2026-10-11`:
mismas elecciones y mismo Play-In; solo cambian décimas.

Límites conocidos:
- P11: en Worlds 2025 el modelo daba «Antes» al 79 % y fue «Después»; 2026 internacional ha
  tenido partidas algo más largas de lo previsto.
- P12, P13 y P18 son casi empates: la elección importa poco en esperanza.
- Ranking de jugadores con un solo torneo de validación: mucho ruido.

## Efecto de parche en la presencia (15-oct, no integrado)

Pedido: aprender de los datos el efecto de buffs, nerfs y reworks y validarlo con los Mundiales 2016–2025.
- **Datos**: wiki de LoL en `wiki.leagueoflegends.com` (Fandom se quedó en V14.21), 274 páginas V6.1–V26.20
  en `data/raw/wiki_parches/` (`lolml parches`). Redirecciones: 25.S1.1–S1.3 = OE 15.01–15.03; 25.S1.4 = 25.04
  = 15.04; 13.2 → 13.1b. Tabla `campeon_parche` (5.200 filas, 257 parches) y `data/revision_parches.csv`
  (1.809 dudosas: ajustes, reworks y mezclas). Reglas sobre «increased/reduced» con atributos invertidos
  (enfriamiento, coste…). 26.20: los 11 buffs y 3 nerfs esperados, más nerfs a Cassiopeia y K'Sante.
- **Modelo** (`crystalball/efecto_parche.py`): binomial por (temporada, parche, campeón):
  logit π = a + b·logit x + c·logit x_último + Σ β_tipo·cambios (+ desplazamiento y β aparte en Mundiales).
  Cambios = parches desde el último jugado hasta el objetivo (en 2026 cuentan el 16.19 y el 16.20).
  En liga el efecto es claro: buff +0,42, nerf −0,56, rework +0,55 (logits); en Mundiales casi igual.
- **Backtest** (`lolml efecto-parche`, `data/gold/efecto_parche_backtest.csv`; 200 torneos simulados por
  Mundial sobre sus series reales):

| Brazo | Log loss | MAE presencia | MAE top 20 | Acierta el más presente | Puntos P14 |
|---|---|---|---|---|---|
| Producción (modelo actual) | 0,324 | 0,103 | 0,278 | 2/10 | 120 |
| Sin parche (recalibrado + último parche) | 0,306 | 0,092 | 0,246 | 4/10 | 200 |
| Con parche | 0,306 | 0,092 | 0,247 | 2/10 | 120 |

  **La información de parche no mejora en Mundiales** (log loss igual; P14 peor) → no se integra.
  La mejora frente a producción viene de la tendencia (presencia en el último parche), no del parche,
  y en 2024–2025 fue peor que producción. Para 2026 ningún brazo cambia la P14: Cassiopeia 1.ª
  (π 0,77 sin parche, 0,60 con parche) por delante de Nocturne (0,63 / 0,54).
- Pendiente (sin prisa): winrate, muertes y P18; revisar el CSV de dudosos.

## 4. Pendientes (cierre V1)

Los plazos de los picks (15-oct, 23-oct y 3-nov) ya pasaron. No consta en el repo qué picks
se enviaron; el post-mortem se hace solo con las predicciones guardadas (decisión de `V1.md`).

- [ ] **Datos de Worlds 2026**: Google Drive corta gdown ("Too many users…", 16-dic). Bajar
  `2026_LoL_esports_match_data_from_OraclesElixir.csv` desde el navegador y
  `uv run lolml download --archivo <csv>`; después `uv run lolml ingest`. Copia de la base
  previa en `data/lol.antes-v1.duckdb` (ignorada).
- [ ] Rellenar `[fases]` en `config/postmortem_2026.toml` con los datos reales (el MVP ya está:
  Knight, mid, con fuentes en el TOML); `uv run lolml postmortem` → `docs/POSTMORTEM_2026.md`,
  y quitar la nota de "pendiente" del README. Después, borrar `data/lol.antes-v1.duckdb`.
- [ ] Publicación (con OK explícito): repo público nuevo `lol-worlds-predictor` con un único
  commit, autor noreply, sin `data/revision_parches.csv`. Antes, revisión de secretos.

## 5. Abandonado

La sesión 3 de Leaguepedia (catálogo de torneos, Rift Rivals, alias de equipos), el modelado
por serie, LightGBM, MLflow y el dashboard quedan fuera de la V1. El cliente de Leaguepedia se
conserva, con tests, por si se retoma.

## 6. Forma de trabajar (traída de la memoria de Claude Code, 2026-11-24)

- Proponer el plan y esperar aprobación antes de escribir código; un commit pequeño por paso.
- Si los datos no cuadran con `docs/PLAN.md` (columnas, códigos de liga), parar y preguntar.
- Preguntas en texto plano, numeradas y con opciones A/B/C y una recomendación (el usuario responde
  «1: A · 2: B»); no usar el diálogo de preguntas.
