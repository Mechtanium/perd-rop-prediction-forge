"""ROP Prediction FORGE as a PERD workflow.

Four operations serve the random forest and SHAP method of Blessing Ekeh's
notebook on Utah FORGE well 58-32. ``evaluate`` trains and scores the forest
against simple benchmarks and ranks the inputs by their SHAP values.
``explain`` breaks one prediction down into the contributions of the inputs.
``score_log`` scores a forest trained on one log against another log sent as
a stream of rows. ``predict_live`` answers a stream of sensor rows with
predicted rates and their main driver. The method itself lives in
``rop_forge.py``.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
from typing import Any, AsyncIterator, Iterator

from perd_worker import WorkflowData, WorkflowStreamInput, WorkflowStreamOutput, workflow

import rop_forge as rf
from user_files import table_of


def _check(name: str, value: float, low: float, high: float) -> None:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and low <= value <= high):
        raise ValueError(f"{name} must lie between {low} and {high}, not {value}.")


def _check_split(split: str, test_fraction: float) -> None:
    if split not in rf.SPLITS:
        raise ValueError(f"split must be 'depth' or 'random', not {split!r}.")
    _check("test_fraction", test_fraction, 0.05, 0.5)


async def _from_thread(items: Iterator[Any]) -> AsyncIterator[Any]:
    """Run a blocking iterator in a thread, so the worker stays responsive.

    The thread stops at its next item after the caller cancels the job.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    cancelled = threading.Event()
    finished = object()

    def work() -> None:
        try:
            for item in items:
                if cancelled.is_set():
                    return
                loop.call_soon_threadsafe(queue.put_nowait, item)
        finally:
            if not cancelled.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, finished)

    task = asyncio.ensure_future(asyncio.to_thread(work))
    try:
        while (item := await queue.get()) is not finished:
            yield item
        await task  # raises the error of the thread, if any
    finally:
        cancelled.set()


def _evaluate(
    table: str,
    split: str,
    test_fraction: float,
    n_trees: int,
    seeds: int,
    seed: int,
    shap_rows: int,
    upstream_protocol: bool,
) -> Iterator[tuple]:
    total = seeds + 2 + (1 if shap_rows else 0)
    yield "progress", "Reading and cleaning the log", 0.0, float(total), 0.0, 0.0
    cleaned = rf.clean(rf.read_log(table))
    yield "progress", f"{len(cleaned)} rows after cleaning", 1.0, float(total), 0.0, 0.0
    result = None
    for item in rf.evaluate(cleaned, split, test_fraction, n_trees, seeds, seed, upstream_protocol):
        if isinstance(item, rf.Evaluation):
            result = item
            continue
        _, index, used, s = item
        yield "seed", f"Seed {used}", s.mae, s.rmse, s.r2, float(used)
        yield "progress", f"Forest {index + 1} of {seeds} trained", float(index + 2), float(total), 0.0, 0.0
    assert result is not None
    maes = [s.mae for s in result.forest]
    r2s = [s.r2 for s in result.forest]
    mean = rf.Score(sum(maes) / seeds, sum(s.rmse for s in result.forest) / seeds, sum(r2s) / seeds)
    yield "score", rf.FOREST, mean.mae, mean.rmse, mean.r2, 1.0
    yield "range", rf.FOREST, min(maes), max(maes), min(r2s), max(r2s)
    for rank, (name, s) in enumerate(result.benchmarks.items(), 2):
        yield "score", name, s.mae, s.rmse, s.r2, float(rank)
    for d, a, p, lin in zip(result.depth, result.actual, result.predicted, result.linear):
        yield "depth", "test", float(d), float(a), float(p), float(lin)
    if shap_rows:
        yield "progress", "Computing SHAP values", float(total - 1), float(total), 0.0, 0.0
        part = rf.split_rows(cleaned[rf.DEPTH].to_numpy(dtype=float), split, test_fraction, seed)
        inputs, rates, _ = rf.prepare(cleaned, part, upstream_protocol)
        model = rf.fit_forest(inputs[part.train], rates[part.train], n_trees, seed)
        ranked = rf.global_importance(model, inputs[part.test], shap_rows, seed)
        for rank, (name, value) in enumerate(ranked, 1):
            yield "shap", name, value, float(rank), 0.0, 0.0
    yield "progress", "Done", float(total), float(total), 0.0, 0.0


@workflow.output_stream
async def evaluate(
    table: str = "",
    split: str = "depth",
    test_fraction: float = 0.2,
    n_trees: int = 100,
    seeds: int = 3,
    seed: int = 42,
    shap_rows: int = 200,
    upstream_protocol: bool = False,
    data: WorkflowData = None,
) -> WorkflowStreamOutput[str, str, float, float, float, float]:
    """Train the random forest, score it against benchmarks on held-out rows and rank the inputs by SHAP value.

    ``table`` is the CSV text of a processed Pason log with the columns
    ``ROP(1 ft)``, ``Depth(ft)``, ``weight on bit (k-lbs)``, ``Surface Torque
    (psi)``, ``Rotary Speed (rpm)``, ``Pump Press (psi)``, ``Temp Out( degF)``
    and ``Flow In (gal/min)``. Empty, it stands for the bundled log of Utah
    FORGE well 58-32. ``split`` is ``"depth"`` to hold out the deepest
    ``test_fraction`` of the rows, or ``"random"`` to draw them at random as
    the notebook does. ``upstream_protocol`` also fits the scaler on all rows
    and so repeats the notebook exactly. The forest trains ``seeds`` times,
    from ``seed`` upward. ``shap_rows`` test rows give the SHAP ranking, and 0
    skips it.

    The answers are rows of six fields, and field 0 names their kind.

    - ``("progress", text, step, total, 0, 0)``
    - ``("seed", "Seed n", MAE, RMSE, R2, seed)``
    - ``("score", model, MAE, RMSE, R2, rank)``, with the forest averaged over the seeds
    - ``("range", model, lowest MAE, highest MAE, lowest R2, highest R2)``
    - ``("depth", "test", depth ft, actual ft/h, forest ft/h, linear ft/h)``
    - ``("shap", input, mean absolute SHAP ft/h, rank, 0, 0)``

    ``data`` is a file with the same columns from PERD's file manager and takes the place of ``table``.
    """
    table = await asyncio.to_thread(table_of, table, data)
    _check_split(split, test_fraction)
    _check("n_trees", n_trees, 1, 1000)
    _check("seeds", seeds, 1, 10)
    _check("seed", seed, 0, 2**31 - 1)
    _check("shap_rows", shap_rows, 0, 2000)
    rows = _evaluate(table, split, test_fraction, int(n_trees), int(seeds), int(seed), int(shap_rows), upstream_protocol)
    async for row in _from_thread(rows):
        yield row


@workflow.unary
async def explain(
    depth_ft: float = 7000.0,
    table: str = "",
    split: str = "depth",
    test_fraction: float = 0.2,
    n_trees: int = 100,
    seed: int = 42,
    upstream_protocol: bool = False,
    data: WorkflowData = None,
) -> str:
    """Explain the predicted rate at one depth with the SHAP contributions of the seven inputs.

    The forest trains on the training rows of ``split``, as in ``evaluate``,
    and explains the logged row nearest to ``depth_ft``. The answer is JSON
    text with the depth, the actual and predicted rates in ft/h, the base
    value, a flag for a test row and the contributions sorted by size. The
    base value and the contributions add up to the prediction.

    ``data`` is a file with the same columns from PERD's file manager and takes the place of ``table``.
    """
    table = await asyncio.to_thread(table_of, table, data)
    _check("depth_ft", depth_ft, 0, 50000)
    _check_split(split, test_fraction)
    _check("n_trees", n_trees, 1, 1000)
    _check("seed", seed, 0, 2**31 - 1)

    def work() -> str:
        cleaned = rf.clean(rf.read_log(table))
        answer = rf.explain_depth(cleaned, depth_ft, split, test_fraction, int(n_trees), int(seed), upstream_protocol)
        return json.dumps(answer)

    return await asyncio.to_thread(work)


def _training_rows(table: str, train_above_ft: float):
    """The cleaned rows of a log above ``train_above_ft``, or all of them if it is 0."""
    cleaned = rf.clean(rf.read_log(table))
    if train_above_ft > 0:
        cleaned = cleaned[cleaned[rf.DEPTH] < train_above_ft]
    if len(cleaned) < 50:
        raise ValueError(f"{len(cleaned)} cleaned rows lie above {train_above_ft} ft, and the forest needs at least 50. Raise train_above_ft or set it to 0.")
    return cleaned


def _forest_on(cleaned, n_trees: int, seed: int):
    """A forest on cleaned rows, on raw inputs, for prediction on other rows."""
    return rf.fit_forest(cleaned[rf.FEATURES].to_numpy(dtype=float), cleaned[rf.TARGET].to_numpy(dtype=float), n_trees, seed)


@workflow.input_stream
async def score_log(
    rows: WorkflowStreamInput[float, float, float, float, float, float, float, float],
    table: str = "",
    n_trees: int = 100,
    seed: int = 42,
    train_above_ft: float = 0.0,
    data: WorkflowData = None,
) -> str:
    """Score a forest trained on one log against the rows of another log.

    The stream carries one row per foot, as ``(depth ft, WOB klbf, surface
    torque psi, rotary speed rpm, pump pressure psi, temperature out degF,
    flow in gpm, measured rate ft/h)``. The forest trains on all cleaned rows
    of ``table`` above ``train_above_ft``, or of the bundled log of well 58-32
    if ``table`` is empty, and 0 stands for all depths. Rows with
    a rate of zero, of 1,000 ft/h or more, or with missing values are skipped,
    as in the cleaning of the notebook. The answer is JSON text with the
    number of rows used and the MAE, RMSE and R2 of the forest and of the
    training mean.

    ``data`` is a file with the same columns from PERD's file manager and takes the place of ``table``.
    """
    table = await asyncio.to_thread(table_of, table, data)
    _check("n_trees", n_trees, 1, 1000)
    _check("seed", seed, 0, 2**31 - 1)
    _check("train_above_ft", train_above_ft, 0, 50000)
    received = []
    async for row in rows:
        values = [float(v) for v in row]
        if all(math.isfinite(v) for v in values) and 0 < values[7] < rf.MAX_ROP:
            received.append(values)
    if len(received) < 2:
        raise ValueError(f"The stream brought {len(received)} usable rows, and scoring needs at least 2. Send rows with a measured rate above zero.")

    def work() -> str:
        import numpy as np

        cleaned = _training_rows(table, train_above_ft)
        model = _forest_on(cleaned, int(n_trees), int(seed))
        data = np.asarray(received)
        predicted = model.predict(data[:, :7])
        training_mean = float(cleaned[rf.TARGET].mean())
        forest = rf.score(data[:, 7], predicted)
        mean = rf.score(data[:, 7], np.full(len(data), training_mean))
        return json.dumps({"rows": len(data), rf.FOREST: forest.__dict__, rf.MEAN: mean.__dict__})

    return await asyncio.to_thread(work)


@workflow.bi_di
async def predict_live(
    rows: WorkflowStreamInput[float, float, float, float, float, float, float],
    table: str = "",
    n_trees: int = 100,
    seed: int = 42,
    train_above_ft: float = 0.0,
    data: WorkflowData = None,
) -> WorkflowStreamOutput[float, float, str, float]:
    """Predict the rate of penetration for a stream of sensor rows, with the main driver of each prediction.

    The stream carries ``(depth ft, WOB klbf, surface torque psi, rotary speed
    rpm, pump pressure psi, temperature out degF, flow in gpm)``. The forest
    trains once on the cleaned rows of ``table`` above ``train_above_ft``, or
    of the bundled log of well 58-32 if ``table`` is empty, and 0 stands for
    all depths. A depth limit above the streamed rows replays drilling ahead
    into unseen rock. The answers are ``(depth ft, predicted rate
    ft/h, input with the largest SHAP contribution, that contribution ft/h)``.
    A forest predicts no rate outside the range of its training rates.

    ``data`` is a file with the same columns from PERD's file manager and takes the place of ``table``.
    """
    table = await asyncio.to_thread(table_of, table, data)
    _check("n_trees", n_trees, 1, 1000)
    _check("seed", seed, 0, 2**31 - 1)
    _check("train_above_ft", train_above_ft, 0, 50000)
    import numpy as np

    cleaned = await asyncio.to_thread(_training_rows, table, train_above_ft)
    model = await asyncio.to_thread(_forest_on, cleaned, int(n_trees), int(seed))
    tree = await asyncio.to_thread(rf.explainer, model)
    async for row in rows:
        values = np.asarray([[float(v) for v in row]])
        if not np.isfinite(values).all():
            raise ValueError(f"The row {list(row)} holds a value that is not a finite number. Send seven numbers per row.")

        def one() -> tuple[float, float, str, float]:
            contributions = np.asarray(tree.shap_values(values, check_additivity=False), dtype=float)[0]
            top = int(np.argmax(np.abs(contributions)))
            return float(values[0, 0]), float(model.predict(values)[0]), rf.SHORT_NAMES[top], float(contributions[top])

        yield await asyncio.to_thread(one)
