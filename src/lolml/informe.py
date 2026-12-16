"""Gráficos del README a partir de los CSV de `lolml evaluar` (y del post-mortem).

matplotlib va solo en el grupo `dev` (`uv sync` lo instala). Imágenes estáticas en
fondo claro; identidad por color + etiqueta directa, nunca solo por color.
"""

from pathlib import Path

import pandas as pd

# Paleta categórica de referencia (posiciones 1–3, validadas en fondo blanco).
# Orden fijo por entidad: el color sigue al modelo, no a su puesto.
COLOR = {"bt": "#257de0", "region": "#f47230", "elo": "#00b894"}
NOMBRE = {
    "bt": "Bradley–Terry",
    "region": "Región más fuerte",
    "elo": "Elo congelado",
    "50%": "Moneda (50 %)",
}
TEXTO, TEXTO_2, REJILLA, NEUTRO = "#191919", "#666666", "#e6e6e6", "#b3b3b3"


def _estilo(plt) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": NEUTRO,
            "axes.labelcolor": TEXTO_2,
            "axes.titlecolor": TEXTO,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXTO_2,
            "ytick.color": TEXTO_2,
            "axes.grid": True,
            "grid.color": REJILLA,
            "grid.linewidth": 0.8,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
        }
    )


def _coma(x: float, decimales: int) -> str:
    return f"{x:.{decimales}f}".replace(".", ",")


def _ejes_con_coma(ax, dx: int, dy: int | None = None) -> None:
    from matplotlib.ticker import FuncFormatter

    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _coma(v, dx)))
    if dy is not None:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _coma(v, dy)))


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover - depende del entorno
        raise RuntimeError("Falta matplotlib: instala el grupo dev con `uv sync`.") from e
    _estilo(plt)
    return plt


def calibracion(cal: pd.DataFrame, destino: Path) -> Path:
    """Probabilidad prevista del favorito frente a su frecuencia real (prueba 2023–25)."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.plot([0.5, 1], [0.5, 1], color=NEUTRO, lw=1.2, ls="--", zorder=1)
    ax.text(0.965, 0.985, "calibración perfecta", color=TEXTO_2, fontsize=8, ha="right", va="top")
    for modelo in ["bt", "region", "elo"]:
        g = cal[cal["modelo"] == modelo].sort_values("p_media")
        if g.empty:
            continue
        ax.plot(
            g["p_media"],
            g["frecuencia"],
            color=COLOR[modelo],
            lw=2,
            marker="o",
            ms=8,
            mec="white",
            mew=2,
            label=NOMBRE[modelo],
            zorder=3,
        )
        ult = g.iloc[0] if modelo == "region" else g.iloc[-1]
        desplaza, alinea = ((-10, 0), "right") if modelo == "region" else ((8, 0), "left")
        ax.annotate(
            NOMBRE[modelo],
            (ult["p_media"], ult["frecuencia"]),
            xytext=desplaza,
            textcoords="offset points",
            color=TEXTO,
            fontsize=9,
            ha=alinea,
            va="center",
        )
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.45, 1.0)
    ax.set_xlabel("Probabilidad prevista del favorito")
    ax.set_ylabel("Frecuencia real de victoria del favorito")
    ax.set_title("Calibración en internacionales 2023–2025 (partidas)")
    _ejes_con_coma(ax, 1, 1)
    ax.legend(frameon=False, loc="upper left", labelcolor=TEXTO)
    fig.text(
        0.01,
        -0.02,
        "Tramos de 0,1 (el último del BT tiene solo 18 partidas). Por debajo de la diagonal, "
        "el modelo se pasa de confiado.",
        color=TEXTO_2,
        fontsize=8,
    )
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino)
    plt.close(fig)
    return destino


def comparacion(res: pd.DataFrame, destino: Path, bloque: str = "prueba") -> Path:
    """Log loss y acierto por modelo: dos paneles de puntos, cada uno con su escala."""
    plt = _pyplot()
    d = res[res["bloque"] == bloque].set_index("modelo")
    modelos = [m for m in ["bt", "region", "elo"] if m in d.index]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.2))
    y = list(range(len(modelos)))[::-1]

    for yi, m in zip(y, modelos, strict=True):
        v = d.loc[m, "log_loss"]
        a1.plot([v], [yi], "o", ms=10, color=COLOR[m], mec="white", mew=2, zorder=3)
        a1.annotate(
            _coma(v, 3),
            (v, yi),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            color=TEXTO,
            fontsize=9,
        )
    if "50%" in d.index:
        moneda = d.loc["50%", "log_loss"]
        a1.axvline(moneda, color=TEXTO_2, lw=1.2, ls="--", zorder=1)
        a1.annotate(
            "moneda",
            (moneda, y[-1] - 0.45),
            xytext=(-4, 0),
            textcoords="offset points",
            ha="right",
            color=TEXTO_2,
            fontsize=8,
        )
    a1.set_yticks(y, [NOMBRE[m] for m in modelos])
    a1.set_xlim(0.60, 0.72)
    a1.set_ylim(-0.7, len(modelos) - 0.4)
    a1.set_title("Log loss (menor es mejor)")
    a1.grid(axis="y", visible=False)
    _ejes_con_coma(a1, 2)

    for yi, m in zip(y, modelos, strict=True):
        p, s_ = d.loc[m, "precision"] * 100, d.loc[m, "precision_series"] * 100
        a2.plot([p, s_], [yi, yi], color=COLOR[m], lw=2, zorder=2)
        a2.plot([p], [yi], "o", ms=10, color=COLOR[m], mec="white", mew=2, zorder=3)
        a2.plot([s_], [yi], "o", ms=10, color="white", mec=COLOR[m], mew=2.5, zorder=3)
        a2.annotate(
            f"{_coma(p, 1)} %",
            (p, yi),
            xytext=(0, -18),
            textcoords="offset points",
            ha="center",
            color=TEXTO,
            fontsize=9,
        )
        a2.annotate(
            f"{_coma(s_, 1)} %",
            (s_, yi),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            color=TEXTO,
            fontsize=9,
        )
    a2.plot([], [], "o", ms=8, color=TEXTO_2, label="por partida")
    a2.plot([], [], "o", ms=8, color="white", mec=TEXTO_2, mew=2, label="por serie")
    a2.legend(frameon=False, loc="lower right", labelcolor=TEXTO, fontsize=9)
    a2.set_xlim(50, 80)
    a2.set_ylim(a1.get_ylim())
    a2.set_yticks(y, [""] * len(modelos))
    a2.set_title("Acierto (%)")
    a2.grid(axis="y", visible=False)
    _ejes_con_coma(a2, 0)
    a2.tick_params(axis="y", left=False)
    n_p = int(d.loc[modelos[0], "n"])
    n_s = int(d.loc[modelos[0], "series"])
    fig.text(
        0.01,
        -0.05,
        f"Torneos internacionales 2023–2025, sin fuga: {n_p} partidas y {n_s} series "
        "entre equipos de regiones distintas. Hiperparámetros elegidos con 2017–2022.",
        color=TEXTO_2,
        fontsize=8,
    )
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino)
    plt.close(fig)
    return destino
