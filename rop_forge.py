"""Rate of penetration prediction with a random forest and SHAP values.

This module holds the method of Blessing Ekeh's notebook on Utah FORGE well
58-32, apart from PERD. It reads the processed Pason log, cleans it as the
notebook does, trains a random forest on seven raw drilling parameters,
scores it against simple benchmarks and explains its predictions with SHAP
values.

The notebook scores the forest on a random 20 % of the rows. Neighbouring
depths are nearly alike, so a random split lets the forest look up the
answer from the rows one foot above and below. The default here holds out a
continuous depth interval at the bottom of the well instead. The option
``upstream_protocol`` restores the random split and the scaling of the
notebook.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

ROOT = Path(__file__).resolve().parent
BUNDLED_LOG = ROOT / "Well_58-32_processed_pason_log.csv"

DEPTH = "Depth(ft)"
TARGET = "ROP(1 ft)"
WH_PRESSURE = "WH Pressure (psi)"
#: The seven inputs of the notebook, in its order.
FEATURES = [
    "Depth(ft)",
    "weight on bit (k-lbs)",
    "Surface Torque (psi)",
    "Rotary Speed (rpm)",
    "Pump Press (psi)",
    "Temp Out( degF)",
    "Flow In (gal/min)",
]
#: Short names of the inputs, for charts and tables.
SHORT_NAMES = ["Depth (ft)", "WOB (klbf)", "Torque (psi)", "RPM", "Pump pressure (psi)", "Temp out (degF)", "Flow in (gpm)"]
REQUIRED = [TARGET, *FEATURES]
#: Rows with a rate above this value are treated as sensor spikes, as in the notebook.
MAX_ROP = 1000.0

FOREST = "Random forest"
MEAN = "Training mean"
MEDIAN = "Training median"
LINEAR = "Linear regression"
PERSISTENCE = "Previous foot"
SPLITS = ("depth", "random")


@dataclass
class Score:
    """Errors of one set of predictions, in ft/h."""

    mae: float
    rmse: float
    r2: float


@dataclass
class Split:
    """Training and test rows of a cleaned log, as positions in depth order."""

    train: np.ndarray
    test: np.ndarray
    name: str


@dataclass
class Evaluation:
    """Scores of the forest over several seeds and of the benchmarks on the same test rows."""

    forest: list[Score]
    benchmarks: dict[str, Score]
    depth: np.ndarray
    actual: np.ndarray
    predicted: np.ndarray
    linear: np.ndarray
    seeds: list[int] = field(default_factory=list)


def read_log(table: str = "") -> "pd.DataFrame":  # noqa: F821
    """Read a drilling log from CSV text, or the bundled log of well 58-32 if the text is empty.

    The table needs the columns of the processed Pason log that the model uses,
    ``ROP(1 ft)`` and the seven inputs in :data:`FEATURES`, with depths in feet.
    """
    import pandas as pd

    if table.strip():
        try:
            frame = pd.read_csv(io.StringIO(table))
        except Exception as error:  # pandas raises several kinds of parser errors
            raise ValueError(f"The table is not readable CSV text ({error}). Upload a comma separated file with a header row.") from None
    else:
        frame = pd.read_csv(BUNDLED_LOG)
    missing = [name for name in REQUIRED if name not in frame.columns]
    if missing:
        raise ValueError(f"The table has no column {', '.join(repr(m) for m in missing)}. Name the columns as in the processed Pason log of well 58-32.")
    for name in REQUIRED:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    return frame


def clean(frame: "pd.DataFrame") -> "pd.DataFrame":  # noqa: F821
    """Clean a log as the notebook does.

    Rows without penetration (rate of zero) and rows with a rate of 1,000 ft/h
    or more are dropped, negative wellhead pressures are set to zero and rows
    with missing values in the used columns are dropped. The rows keep their
    order, so a random split draws the same rows as in the notebook.
    """
    rows = frame[frame[TARGET] > 0].copy()
    if WH_PRESSURE in rows.columns:
        rows.loc[rows[WH_PRESSURE] < 0, WH_PRESSURE] = 0
    rows = rows.dropna(subset=REQUIRED)
    rows = rows[rows[TARGET] < MAX_ROP]
    return rows


def split_rows(depths: np.ndarray, split: str = "depth", test_fraction: float = 0.2, seed: int = 42) -> Split:
    """Choose the test rows of a cleaned log from its depths, as positions in the log.

    ``"depth"`` holds out the deepest ``test_fraction`` of the rows, a
    continuous interval below all training rows, as a model meets it while
    drilling ahead. ``"random"`` draws the test rows at random, as
    ``train_test_split`` of scikit-learn does in the notebook.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be 'depth' or 'random', not {split!r}.")
    if not 0.05 <= test_fraction <= 0.5:
        raise ValueError(f"test_fraction must lie between 0.05 and 0.5, not {test_fraction}.")
    count = len(depths)
    if count < 50:
        raise ValueError(f"The cleaned log has {count} rows, and the model needs at least 50. Upload a longer log.")
    positions = np.arange(count)
    if split == "random":
        from sklearn.model_selection import train_test_split

        train, test = train_test_split(positions, test_size=test_fraction, random_state=seed)
        return Split(np.asarray(train), np.asarray(test), split)
    order = np.argsort(np.asarray(depths, dtype=float), kind="stable")
    cut = int(round(count * (1 - test_fraction)))
    return Split(np.sort(order[:cut]), np.sort(order[cut:]), split)


def score(actual: np.ndarray, predicted: np.ndarray) -> Score:
    """MAE, RMSE and :math:`R^2` of predictions."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    return Score(
        float(mean_absolute_error(actual, predicted)),
        float(math.sqrt(mean_squared_error(actual, predicted))),
        float(r2_score(actual, predicted)),
    )


def fit_forest(inputs: np.ndarray, rates: np.ndarray, n_trees: int = 100, seed: int = 42, n_jobs: int = -1):
    """A random forest of ``n_trees`` trees with the settings of the notebook."""
    from sklearn.ensemble import RandomForestRegressor

    return RandomForestRegressor(n_estimators=n_trees, random_state=seed, n_jobs=n_jobs).fit(inputs, rates)


def prepare(cleaned: "pd.DataFrame", part: Split, upstream_protocol: bool):  # noqa: F821
    """Scaled inputs and rates of a cleaned log.

    The notebook fits the min-max scaler on all rows, test rows included. The
    default fits it on the training rows alone. A forest splits on thresholds,
    so the scaling changes its predictions only through the placement of the
    thresholds between neighbouring values.
    """
    from sklearn.preprocessing import MinMaxScaler

    inputs = cleaned[FEATURES].to_numpy(dtype=float)
    rates = cleaned[TARGET].to_numpy(dtype=float)
    scaler = MinMaxScaler().fit(inputs if upstream_protocol else inputs[part.train])
    return scaler.transform(inputs), rates, scaler


def evaluate(
    cleaned: "pd.DataFrame",  # noqa: F821
    split: str = "depth",
    test_fraction: float = 0.2,
    n_trees: int = 100,
    seeds: int = 3,
    seed: int = 42,
    upstream_protocol: bool = False,
) -> Iterator[tuple]:
    """Train and score the forest over several seeds, then the benchmarks.

    The generator yields ``("seed", index, seed, Score)`` after each forest
    and ends with an :class:`Evaluation`. The first forest uses ``seed``, and
    the split uses ``seed`` too when it is random. The benchmarks are the
    mean and the median rate of the training rows, a linear regression on the
    same seven inputs and the rate of the previous foot. The last one uses the
    measured rate one row above, which a real-time model would know, so it
    marks the accuracy that the recent rate alone provides.
    """
    from sklearn.linear_model import LinearRegression

    part = split_rows(cleaned[DEPTH].to_numpy(dtype=float), split, test_fraction, seed)
    inputs, rates, _ = prepare(cleaned, part, upstream_protocol)
    train_x, train_y = inputs[part.train], rates[part.train]
    test_x, test_y = inputs[part.test], rates[part.test]
    used = [seed + k for k in range(seeds)]
    scores, first = [], None
    for index, s in enumerate(used):
        predicted = fit_forest(train_x, train_y, n_trees, s).predict(test_x)
        first = predicted if first is None else first
        scores.append(score(test_y, predicted))
        yield "seed", index, s, scores[-1]

    linear = LinearRegression().fit(train_x, train_y).predict(test_x)
    order = np.argsort(cleaned[DEPTH].to_numpy(), kind="stable")
    previous = np.empty_like(rates)
    previous[order[1:]] = rates[order[:-1]]
    previous[order[0]] = rates[order[0]]
    benchmarks = {
        MEAN: score(test_y, np.full(len(test_y), train_y.mean())),
        MEDIAN: score(test_y, np.full(len(test_y), np.median(train_y))),
        LINEAR: score(test_y, linear),
        PERSISTENCE: score(test_y, previous[part.test]),
    }
    depth = cleaned[DEPTH].to_numpy(dtype=float)[part.test]
    sort = np.argsort(depth, kind="stable")
    yield Evaluation(scores, benchmarks, depth[sort], test_y[sort], first[sort], linear[sort], used)


def explainer(model):
    """A SHAP tree explainer of a fitted forest."""
    import shap

    return shap.TreeExplainer(model)


def shap_values(model, inputs: np.ndarray) -> tuple[np.ndarray, float]:
    """SHAP values of the rows of ``inputs`` and the base value of the forest.

    The SHAP values of a row add up to the prediction minus the base value,
    the mean prediction over the training rows.

    .. math:: \\hat{y}(x) = \\phi_0 + \\sum_{j=1}^{7} \\phi_j(x)

    where:

    - :math:`\\hat{y}(x)` is the predicted rate of row :math:`x`
    - :math:`\\phi_0` is the base value
    - :math:`\\phi_j(x)` is the contribution of input :math:`j`
    """
    tree = explainer(model)
    values = np.asarray(tree.shap_values(inputs, check_additivity=False), dtype=float)
    base = float(np.ravel(tree.expected_value)[0])
    return values, base


def global_importance(model, inputs: np.ndarray, rows: int = 200, seed: int = 42) -> list[tuple[str, float]]:
    """Mean absolute SHAP value of the inputs over a sample of ``rows`` rows, largest first."""
    pick = np.random.default_rng(seed).choice(len(inputs), size=min(rows, len(inputs)), replace=False)
    values, _ = shap_values(model, inputs[np.sort(pick)])
    mean = np.abs(values).mean(axis=0)
    return sorted(zip(SHORT_NAMES, (float(v) for v in mean)), key=lambda item: -item[1])


def explain_depth(
    cleaned: "pd.DataFrame",  # noqa: F821
    depth_ft: float,
    split: str = "depth",
    test_fraction: float = 0.2,
    n_trees: int = 100,
    seed: int = 42,
    upstream_protocol: bool = False,
) -> dict:
    """SHAP contributions to the prediction at the logged depth nearest to ``depth_ft``.

    The forest trains on the training rows of the chosen split, and the
    answer says whether the explained row belongs to the test rows.
    """
    part = split_rows(cleaned[DEPTH].to_numpy(dtype=float), split, test_fraction, seed)
    inputs, rates, _ = prepare(cleaned, part, upstream_protocol)
    model = fit_forest(inputs[part.train], rates[part.train], n_trees, seed)
    depths = cleaned[DEPTH].to_numpy(dtype=float)
    row = int(np.argmin(np.abs(depths - depth_ft)))
    values, base = shap_values(model, inputs[row : row + 1])
    raw = cleaned[FEATURES].to_numpy(dtype=float)[row]
    return {
        "depth_ft": float(depths[row]),
        "in_test_rows": bool(np.isin(row, part.test)),
        "actual_ft_per_h": float(rates[row]),
        "predicted_ft_per_h": float(model.predict(inputs[row : row + 1])[0]),
        "base_value_ft_per_h": base,
        "contributions": [
            {"input": name, "value": float(v), "shap_ft_per_h": float(s)}
            for name, v, s in sorted(zip(SHORT_NAMES, raw, values[0]), key=lambda item: -abs(item[2]))
        ],
    }


def synthetic_log(rows: int = 600, seed: int = 0) -> "pd.DataFrame":  # noqa: F821
    """A small synthetic drilling log with the columns of the processed Pason log, for tests.

    The rate falls with depth and rises with rotary speed and flow, with noise.
    """
    import pandas as pd

    rng = np.random.default_rng(seed)
    depth = np.linspace(100, 7000, rows)
    rpm = rng.uniform(40, 160, rows)
    flow = rng.uniform(500, 1100, rows)
    wob = 2 + depth / 1000 + rng.normal(0, 0.5, rows)
    rop = 300 * np.exp(-depth / 1500) + 0.1 * rpm + 0.02 * flow + rng.normal(0, 2, rows)
    return pd.DataFrame(
        {
            DEPTH: depth,
            TARGET: np.clip(rop, 0.5, None),
            FEATURES[1]: wob,
            FEATURES[2]: 200 + 0.05 * depth + rng.normal(0, 20, rows),
            FEATURES[3]: rpm,
            FEATURES[4]: 400 + 0.25 * depth + rng.normal(0, 30, rows),
            FEATURES[5]: 90 + depth / 150 + rng.normal(0, 1, rows),
            FEATURES[6]: flow,
            WH_PRESSURE: rng.normal(0, 5, rows),
        }
    )


def stream_rows(cleaned: "pd.DataFrame", below_ft: float, step: int = 1, with_rate: bool = False) -> list[tuple]:  # noqa: F821
    """Rows of a cleaned log at and below ``below_ft``, as tuples for the streaming operations.

    The tuples hold the seven inputs in the order of :data:`FEATURES`, and the
    measured rate last if ``with_rate`` is set. ``step`` keeps one row in that many.
    """
    rows = cleaned[cleaned[DEPTH] >= below_ft].sort_values(DEPTH, kind="stable")
    columns = FEATURES + ([TARGET] if with_rate else [])
    return [tuple(float(v) for v in row) for row in rows[columns].to_numpy()[:: max(1, int(step))]]
