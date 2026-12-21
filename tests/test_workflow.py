"""Tests of the operations, called as the worker calls them."""

import asyncio
import json

import pytest
from test_rop_forge import synthetic_table

import rop_forge as rf
import workflow


def collect(stream):
    async def run():
        return [item async for item in stream]

    return asyncio.run(run())


async def feed(rows):
    for row in rows:
        yield row


def test_the_four_operations_are_registered():
    assert sorted(workflow.workflow.ops) == ["evaluate", "explain", "predict_live", "score_log"]
    modes = {name: op.mode for name, op in workflow.workflow.ops.items()}
    assert modes == {"evaluate": "output_stream", "explain": "unary", "score_log": "input_stream", "predict_live": "bi_di"}


def test_evaluate_streams_typed_rows_of_all_kinds():
    rows = collect(workflow.evaluate(table=synthetic_table(), n_trees=10, seeds=3, shap_rows=20))
    types = workflow.workflow.ops["evaluate"].output_item_types
    assert all(tuple(type(v) for v in row) == types for row in rows)
    kinds = [row[0] for row in rows]
    assert kinds.count("seed") == 3 and kinds.count("range") == 1 and kinds.count("shap") == 7
    assert kinds.count("depth") == 80
    scores = {row[1]: row for row in rows if row[0] == "score"}
    assert set(scores) == {rf.FOREST, rf.MEAN, rf.MEDIAN, rf.LINEAR, rf.PERSISTENCE}
    low, high = next(row for row in rows if row[0] == "range")[2:4]
    assert low <= scores[rf.FOREST][2] <= high
    assert rows[-1][:2] == ("progress", "Done")


def test_evaluate_repeats_the_notebook_on_the_bundled_log():
    rows = collect(workflow.evaluate(split="random", seeds=1, shap_rows=0, upstream_protocol=True))
    forest = next(row for row in rows if row[0] == "score" and row[1] == rf.FOREST)
    assert forest[2] == pytest.approx(8.93, abs=0.005)
    assert forest[4] == pytest.approx(0.8524, abs=0.00005)


def test_explain_answers_json_that_adds_up():
    answer = json.loads(asyncio.run(workflow.explain(depth_ft=500.0, table=synthetic_table(), n_trees=10)))
    total = answer["base_value_ft_per_h"] + sum(item["shap_ft_per_h"] for item in answer["contributions"])
    assert total == pytest.approx(answer["predicted_ft_per_h"], abs=1e-6)
    assert len(answer["contributions"]) == 7 and not answer["in_test_rows"]


def test_score_log_scores_streamed_rows():
    table = synthetic_table()
    cleaned = rf.clean(rf.read_log(table))
    rows = rf.stream_rows(cleaned, 5000.0, 1, with_rate=True) + [(1.0,) * 7 + (0.0,)]
    answer = json.loads(asyncio.run(workflow.score_log(feed(rows), table=table, n_trees=10, train_above_ft=5000.0)))
    assert answer["rows"] == len(rows) - 1
    assert set(answer) == {"rows", rf.FOREST, rf.MEAN}
    assert answer[rf.FOREST]["mae"] < answer[rf.MEAN]["mae"]


def test_predict_live_answers_each_row():
    table = synthetic_table()
    cleaned = rf.clean(rf.read_log(table))
    rows = rf.stream_rows(cleaned, 6000.0, 5)
    answers = collect(workflow.predict_live(feed(rows), table=table, n_trees=10, train_above_ft=6000.0))
    types = workflow.workflow.ops["predict_live"].output_item_types
    assert len(answers) == len(rows)
    assert all(tuple(type(v) for v in a) == types for a in answers)
    assert [a[0] for a in answers] == [r[0] for r in rows]
    assert all(a[2] in rf.SHORT_NAMES for a in answers)


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: collect(workflow.evaluate(split="kfold")), "split"),
        (lambda: collect(workflow.evaluate(test_fraction=0.9)), "test_fraction"),
        (lambda: collect(workflow.evaluate(n_trees=0)), "n_trees"),
        (lambda: collect(workflow.evaluate(seeds=float("nan"))), "seeds"),
        (lambda: collect(workflow.evaluate(table="a,b\n1,2")), "no column"),
        (lambda: asyncio.run(workflow.explain(depth_ft=-5.0)), "depth_ft"),
        (lambda: asyncio.run(workflow.score_log(feed([]))), "usable rows"),
        (lambda: collect(workflow.predict_live(feed([]), train_above_ft=50.0)), "at least 50"),
    ],
)
def test_bad_arguments_are_refused(call, message):
    with pytest.raises(ValueError, match=message):
        call()
