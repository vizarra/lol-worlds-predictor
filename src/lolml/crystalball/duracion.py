"""Duración de cada partida según la diferencia de fuerza del Bradley–Terry.

log(minutos) = a + b·Δ + c·Δ² + ε, con Δ = fuerza del ganador − fuerza del
perdedor (logits del BT, con el nivel de liga si es internacional) y ε uno de los
residuos reales (conserva la forma de las colas).

Sin fuga: Δ de cada partida real sale de un BT ajustado el día 1 de su mes solo
con partidas anteriores. Datos: la temporada del corte (año natural) en la lista
fija de ligas y los eventos internacionales desde `corte.year − anios_internacionales`.
En 2026: −0,038 por logit, −0,009·Δ²; ganar siendo 2 logits mejor ≈ 29,5 min y
perder siendo 1 logit mejor ≈ 33,3 min. Ser internacional apenas cambia la
duración a igual Δ (−0,7 %), así que no lleva término propio.

Efecto de torneo: la fracción de partidas cortas de cada evento internacional se
aleja de la prevista más de lo que explica el azar (meta y parche del evento). Cada
torneo simulado lleva un desplazamiento común u ~ N(0, σ_evento) del log de la
duración, con σ_evento² = var(medias de residuo por evento) − σ²/n medio.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from lolml.crystalball import internacionales as I
from lolml.models import bt as BT


@dataclass
class ModeloDuracion:
    coef: np.ndarray  # (3,) a, b, c (año del corte, fuera de Worlds)
    residuos: np.ndarray
    n: int
    n_internacional: int
    sigma_evento: float = 0.0
    efecto_worlds: float = 0.0  # log; Worlds dura más a igual Δ
    se_worlds: float = 0.0
    efectos_anio: dict | None = None  # años anteriores al corte, respecto al del corte

    def media_log(self, dw: np.ndarray, worlds: bool = False) -> np.ndarray:
        dw = np.asarray(dw, float)
        base = self.coef[0] + self.coef[1] * dw + self.coef[2] * dw**2
        return base + (self.efecto_worlds if worlds else 0.0)

    def mediana(self, dw, worlds: bool = False) -> np.ndarray:
        return np.exp(self.media_log(dw, worlds) + np.median(self.residuos))


def preparar(
    partidas: pd.DataFrame,
    minutos: pd.DataFrame,  # gameid, minutos
    corte: pd.Timestamp,
    params_bt: BT.ParamsBT,
    anios_internacionales: int = 3,
) -> pd.DataFrame:
    """Partidas para ajustar la duración, con Δ del ganador walk-forward."""
    ev = I.eventos(partidas, corte, corte.year - anios_internacionales)
    temporada = partidas[
        (partidas["date"] >= pd.Timestamp(corte.year, 1, 1))
        & (partidas["date"] < corte)
        & ~partidas["gameid"].isin(ev["gameid"])
    ]
    datos = pd.concat([temporada.assign(evento=""), ev], ignore_index=True)
    datos = datos.merge(minutos, on="gameid", how="inner").dropna(subset=["minutos"])
    datos["mes"] = datos["date"].dt.to_period("M").dt.to_timestamp()
    partes = []
    for mes, d in datos.groupby("mes"):
        m = BT.ajustar(partidas, mes, params_bt)
        p = np.clip(m.predecir(d), 1e-9, 1 - 1e-9)
        partes.append(d.assign(delta_azul=np.log(p / (1 - p)) - m.beta))
    datos = pd.concat(partes, ignore_index=True)
    datos["dw"] = np.where(datos["blue_win"] == 1, datos["delta_azul"], -datos["delta_azul"])
    return datos


def ajustar(datos: pd.DataFrame, efecto_worlds: bool = True) -> ModeloDuracion:
    """OLS con Δ, Δ², efecto Worlds y un efecto por año (referencia: el último año).

    En 2023–2025 Worlds acabó antes del minuto 32 en el 62/48/49 % de las partidas
    frente al 52–67 % de MSI, EWC y FST; a igual Δ y año dura un 3,6 % más (±1,3 %).
    """
    dw = datos["dw"].to_numpy(float)
    y = np.log(datos["minutos"].to_numpy(float))
    anio = datos["date"].dt.year.to_numpy()
    ref = int(anio.max())
    otros = sorted(int(a) for a in np.unique(anio) if a != ref)
    cols = [np.ones(len(dw)), dw, dw**2]
    if efecto_worlds:
        cols.append(datos["evento"].str.startswith("WLDs").to_numpy(float))
    cols += [(anio == a).astype(float) for a in otros]
    X = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ coef
    s2 = r.var(ddof=X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
    k = 4 if efecto_worlds else 3
    return ModeloDuracion(
        coef=coef[:3],
        residuos=r,
        n=len(y),
        n_internacional=int((datos["evento"] != "").sum()),
        sigma_evento=sigma_evento(r, datos["evento"].to_numpy()),
        efecto_worlds=float(coef[3]) if efecto_worlds else 0.0,
        se_worlds=float(se[3]) if efecto_worlds else 0.0,
        efectos_anio={a: float(c) for a, c in zip(otros, coef[k:], strict=True)},
    )


def sigma_evento(residuos: np.ndarray, evento: np.ndarray) -> float:
    """σ del efecto de torneo (entre eventos internacionales, sin el ruido de muestreo)."""
    d = pd.DataFrame({"evento": evento, "r": residuos})
    g = d[d["evento"] != ""].groupby("evento")["r"].agg(["mean", "size"])
    if len(g) < 2:
        return 0.0
    entre = g["mean"].var(ddof=1) - (np.var(residuos) / g["size"]).mean()
    return float(np.sqrt(max(entre, 0.0)))


def muestrear(
    modelo: ModeloDuracion,
    dw: np.ndarray,
    rng: np.random.Generator,
    sim: np.ndarray | None = None,
    worlds: bool = False,
) -> np.ndarray:
    """Minutos de cada partida simulada a partir de Δ del ganador. Con `sim` (torneo
    de cada partida), cada torneo lleva su desplazamiento común u ~ N(0, σ_evento).
    `worlds`: suma el efecto Worlds."""
    eps = modelo.residuos[rng.integers(len(modelo.residuos), size=len(dw))]
    u = 0.0
    if sim is not None:
        n_sim = int(sim.max()) + 1
        if modelo.sigma_evento > 0:
            u = u + rng.normal(0.0, modelo.sigma_evento, n_sim)[sim]
        if worlds and modelo.se_worlds > 0:  # incertidumbre del efecto Worlds, por torneo
            u = u + rng.normal(0.0, modelo.se_worlds, n_sim)[sim]
    return np.exp(modelo.media_log(dw, worlds) + u + eps)
