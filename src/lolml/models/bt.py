"""Bradley–Terry con nivel por linaje de liga (modelo principal del plan).

    logit P(azul gana) = (θ_azul − θ_rojo) + (λ_lin(azul) − λ_lin(rojo))·[internacional] + β

Regresión logística L2 sin intercepto, con pesos 0.5^(días/vida_media) y un peso
extra para las partidas internacionales. λ solo se activa en cruces entre
linajes, así que solo los internacionales informan del nivel de cada liga; un
equipo con pocos internacionales hereda el nivel de su liga.

La incertidumbre se aproxima por Laplace: el ajuste es el MAP de un modelo con
prior N(0, I) y verosimilitud ponderada por C·peso, así que la covarianza del
vector completo de parámetros es la inversa de la Hessiana penalizada.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu
from sklearn.linear_model import LogisticRegression

BETA = "__azul__"


@dataclass(frozen=True)
class ParamsBT:
    vida_media: float = 180.0  # días
    C: float = 1.0
    peso_internacional: float = 3.0

    def dict(self) -> dict:
        return asdict(self)


def pesos(partidas: pd.DataFrame, corte: pd.Timestamp, params: ParamsBT) -> np.ndarray:
    dias = (corte - partidas["date"]).dt.total_seconds().to_numpy() / 86400.0
    w = 0.5 ** (np.maximum(dias, 0.0) / params.vida_media)
    return w * np.where(partidas["internacional"].to_numpy(), params.peso_internacional, 1.0)


@dataclass
class ModeloBT:
    params: ParamsBT
    corte: pd.Timestamp
    columnas: list[str]  # equipos, luego "lin:<linaje>", luego BETA
    coef: np.ndarray
    _H: sparse.csc_matrix
    linaje_actual: dict[str, str]  # linaje más reciente de cada equipo en el entrenamiento
    _lu: object = None

    @property
    def indice(self) -> dict[str, int]:
        return {c: i for i, c in enumerate(self.columnas)}

    @property
    def beta(self) -> float:
        return float(self.coef[-1])

    def fuerza(self, equipo: str, linaje: str | None = None) -> float:
        """θ + λ (en logits). Equipo desconocido: θ = 0 (hereda su liga)."""
        idx = self.indice
        linaje = linaje if linaje is not None else self.linaje_actual.get(equipo, "")
        th = self.coef[idx[equipo]] if equipo in idx else 0.0
        la = self.coef[idx[f"lin:{linaje}"]] if f"lin:{linaje}" in idx else 0.0
        return float(th + la)

    def p_partida(self, a: str, b: str, lado: str = "neutral") -> float:
        """P(a gana una partida a b). `lado`: 'azul' (a en azul), 'rojo' o 'neutral'."""
        d = self.fuerza(a) - self.fuerza(b)
        if lado == "azul":
            return _sig(d + self.beta)
        if lado == "rojo":
            return _sig(d - self.beta)
        return 0.5 * (_sig(d + self.beta) + _sig(d - self.beta))

    def predecir(self, partidas: pd.DataFrame) -> np.ndarray:
        """P(azul gana) para cada partida, mismo diseño que el ajuste (λ solo si internacional)."""
        idx = self.indice

        def valor(claves):
            return np.array([self.coef[idx[k]] if k in idx else 0.0 for k in claves])

        d = valor(partidas["blue"]) - valor(partidas["red"])
        lam = valor("lin:" + partidas["linaje_blue"]) - valor("lin:" + partidas["linaje_red"])
        d = d + np.where(partidas["internacional"].to_numpy(), lam, 0.0)
        return _sig(d + self.beta)

    def covarianza(self, columnas: list[str]) -> np.ndarray:
        """Bloque de la covarianza de Laplace para las columnas pedidas."""
        idx = self.indice
        cols = [idx[c] for c in columnas]
        if self._lu is None:
            self._lu = splu(self._H)
        lu = self._lu
        E = np.zeros((self._H.shape[0], len(cols)))
        E[cols, range(len(cols))] = 1.0
        return lu.solve(E)[cols, :]

    def muestrear_fuerzas(self, equipos: list[str], n: int, rng: np.random.Generator) -> np.ndarray:
        """(n, len(equipos)) fuerzas θ+λ perturbando el vector conjunto de parámetros.

        Se muestrean juntos los θ de los equipos y los λ de sus linajes: la
        incertidumbre sobre una liga mueve a todos sus equipos a la vez.
        """
        idx = self.indice
        cols = []
        for e in equipos:
            if e in idx and e not in cols:
                cols.append(e)
            lin = f"lin:{self.linaje_actual.get(e, '')}"
            if lin in idx and lin not in cols:
                cols.append(lin)
        media = self.coef[[idx[c] for c in cols]]
        cov = self.covarianza(cols)
        cov = 0.5 * (cov + cov.T)
        muestras = rng.multivariate_normal(media, cov, size=n, method="cholesky")
        pos = {c: i for i, c in enumerate(cols)}
        out = np.zeros((n, len(equipos)))
        for j, e in enumerate(equipos):
            if e in pos:
                out[:, j] += muestras[:, pos[e]]
            lin = f"lin:{self.linaje_actual.get(e, '')}"
            if lin in pos:
                out[:, j] += muestras[:, pos[lin]]
        return out


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def disenar(partidas: pd.DataFrame, columnas: list[str] | None = None):
    """Matriz dispersa del diseño. Devuelve (X, columnas)."""
    equipos = sorted(set(partidas["blue"]) | set(partidas["red"]))
    inter = partidas["internacional"].to_numpy()
    lins = sorted(set(partidas.loc[inter, "linaje_blue"]) | set(partidas.loc[inter, "linaje_red"]))
    columnas = columnas or [*equipos, *(f"lin:{x}" for x in lins), BETA]
    idx = {c: i for i, c in enumerate(columnas)}
    n = len(partidas)
    r = np.arange(n)
    filas = [r, r, r]
    cols = [
        partidas["blue"].map(idx).to_numpy(),
        partidas["red"].map(idx).to_numpy(),
        np.full(n, idx[BETA]),
    ]
    vals = [np.ones(n), -np.ones(n), np.ones(n)]
    ri = r[inter]
    filas += [ri, ri]
    cols += [
        partidas.loc[inter, "linaje_blue"].map(lambda x: idx[f"lin:{x}"]).to_numpy(),
        partidas.loc[inter, "linaje_red"].map(lambda x: idx[f"lin:{x}"]).to_numpy(),
    ]
    vals += [np.ones(len(ri)), -np.ones(len(ri))]
    X = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(filas), np.concatenate(cols))),
        shape=(n, len(columnas)),
    )
    return X, columnas


def ajustar(
    partidas: pd.DataFrame, corte: pd.Timestamp, params: ParamsBT, min_peso: float = 1e-4
) -> ModeloBT:
    """Ajusta con las partidas ANTERIORES a `corte` (las demás se ignoran)."""
    train = partidas[partidas["date"] < corte]
    w = pesos(train, corte, params)
    keep = w >= min_peso  # partidas con peso despreciable no aportan y ralentizan
    train, w = train[keep], w[keep]
    X, columnas = disenar(train)
    y = train["blue_win"].to_numpy()
    lr = LogisticRegression(C=params.C, fit_intercept=False, max_iter=2000, tol=1e-6)
    lr.fit(X, y, sample_weight=w)
    coef = lr.coef_[0]
    p = _sig(X @ coef)
    D = sparse.diags(params.C * w * p * (1 - p))
    H = (X.T @ D @ X + sparse.identity(X.shape[1])).tocsc()
    ult = pd.concat(
        [
            train[["date", "blue", "linaje_blue"]].set_axis(["date", "e", "lin"], axis=1),
            train[["date", "red", "linaje_red"]].set_axis(["date", "e", "lin"], axis=1),
        ]
    )
    ult = ult[ult["lin"] != ""].sort_values("date").groupby("e")["lin"].last()
    return ModeloBT(params, corte, columnas, coef, H, ult.to_dict())


def tabla_fuerzas(modelo: ModeloBT, equipos: list[str] | None = None) -> pd.DataFrame:
    """Fuerza θ+λ, su error típico y el equivalente en puntos Elo de cada equipo."""
    idx = modelo.indice
    equipos = equipos or [c for c in modelo.columnas if not c.startswith("lin:") and c != BETA]
    filas = []
    for e in equipos:
        lin = modelo.linaje_actual.get(e, "")
        cols = [c for c in (e, f"lin:{lin}") if c in idx]
        cov = modelo.covarianza(cols) if cols else np.zeros((0, 0))
        se = float(np.sqrt(cov.sum())) if cols else float("nan")
        f = modelo.fuerza(e)
        elo_eq = 1500 + f * 400 / np.log(10)
        filas.append({"equipo": e, "linaje": lin, "fuerza": f, "se": se, "elo_eq": elo_eq})
    return pd.DataFrame(filas).sort_values("fuerza", ascending=False).reset_index(drop=True)
