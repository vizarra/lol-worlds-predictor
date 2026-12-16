"""docs/PICKS_2026.md: pick del Play-In y respuestas de la Crystal Ball listas para copiar.

Las opciones de las preguntas de sí/no o de valor se escriben tal como aparecen en el
juego (vienen de config/crystalball_2026.toml); jugadores, equipos y campeones van con
el nombre de Oracle's Elixir. Se avisa de los casi empates:
- opción: la segunda está a menos de `umbral_opcion` (5 puntos) de la primera;
- ranking: la segunda tiene al menos `umbral_ranking` (85 %) de los puntos esperados.
"""


def casi_empate(r: dict, umbral_opcion: float = 0.05, umbral_ranking: float = 0.85) -> bool:
    ops = r["opciones"]
    if len(ops) < 2:
        return False
    (_, v1), (_, v2) = ops[0], ops[1]
    if r["tipo"] == "ranking":
        return v1 > 0 and v2 >= umbral_ranking * v1
    return (v1 - v2) < umbral_opcion


def _valor(v: float, tipo: str) -> str:
    return f"{v:.1f} pts esperados" if tipo == "ranking" else f"{v:.1%}"


def generar_md(playin: list[tuple[str, float]], crystal: list[dict], meta: dict) -> str:
    ganador, p = max(playin, key=lambda x: x[1])
    lineas = [
        "# Picks de Worlds 2026",
        "",
        f"Generado el {meta['generado']} con datos de Oracle's Elixir hasta el "
        f"{meta['datos_hasta']} · "
        f"{meta['n']:,} simulaciones · semilla {meta['seed']}. Datos: Oracle's Elixir y "
        "Leaguepedia (CC BY-SA).",
        "",
        "## Play-In",
        "",
        f"**Pick: {ganador}** ({p:.1%} de ganar el Play-In).",
        "",
        "| Equipo | P(gana el Play-In) |",
        "|---|---|",
    ]
    lineas += [f"| {e} | {v:.1%} |" for e, v in sorted(playin, key=lambda x: -x[1])]
    lineas += [
        "",
        "## Crystal Ball",
        "",
        "Opciones escritas como en el juego; ⚠️ = casi empate (la elección importa poco).",
        "",
        "| # | Pregunta | Respuesta | Probabilidad | Siguiente |",
        "|---|---|---|---|---|",
    ]
    avisos, notas = [], []
    for r in sorted(crystal, key=lambda x: x["id"]):
        (eleccion, v), *resto = r["opciones"]
        sig = f"{resto[0][0]} ({_valor(resto[0][1], r['tipo'])})" if resto else ""
        marca = " ⚠️" if casi_empate(r) else ""
        if marca:
            avisos.append(r["id"])
        valor = _valor(v, r["tipo"])
        nota = r.get("detalle", {}).get("nota")
        if nota:  # respuesta fijada a mano: sin probabilidad de un solo modelo
            marca = " ⚠️"
            notas.append(f"- **P{r['id']}**: {nota}")
            valor, sig = "fijada (ver nota)", ""
        lineas.append(f"| {r['id']} | {r['pregunta']} | **{eleccion}**{marca} | {valor} | {sig} |")
    lineas += [
        "",
        f"Casi empates: {', '.join(f'P{i}' for i in avisos) if avisos else 'ninguno'}.",
        *([""] + ["Notas:"] + notas if notas else []),
        "Preguntas de ranking (6, 7, 8, 12, 14, 15, 16): 50/20/10 pts si el elegido acaba "
        "1.º/2.º/3.º; el valor es la puntuación esperada.",
        "",
    ]
    return "\n".join(lineas)
