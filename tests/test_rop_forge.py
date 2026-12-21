"""Tests of the method, apart from PERD."""

import numpy as np
import pytest

import rop_forge as rf


def synthetic_table(rows: int = 400, seed: int = 0) -> str:
    return rf.synthetic_log(rows, seed).to_csv(index=False)


def test_the_bundled_log_cleans_as_in_the_notebook():
    raw = rf.read_log("")
    assert len(raw) == 7311
    assert len(rf.clean(raw)) == 7305


def test_the_original_result_is_reproduced():
    """The notebook reports MAE 8.93 ft/h, RMSE 28.45 ft/h and R2 0.8524 on its random split."""
    cleaned = rf.clean(rf.read_log(""))
    *_, result = rf.evaluate(cleaned, "random", 0.2, 100, 1, 42, upstream_protocol=True)
    first = result.forest[0]
    assert first.mae == pytest.approx(8.93, abs=0.005)
    assert first.rmse == pytest.approx(28.45, abs=0.005)
    assert first.r2 == pytest.approx(0.8524, abs=0.00005)


def test_the_depth_split_holds_out_the_deepest_rows():
    depths = np.array([5.0, 1.0, 3.0, 2.0, 4.0] * 20) + np.repeat(np.arange(20) * 10.0, 5)
    part = rf.split_rows(depths, "depth", 0.2)
    assert len(part.test) == 20 and len(part.train) == 80
    assert depths[part.test].min() > depths[part.train].max()


def test_the_random_split_matches_scikit_learn():
    from sklearn.model_selection import train_test_split

    part = rf.split_rows(np.arange(100.0), "random", 0.25, 7)
    train, test = train_test_split(np.arange(100), test_size=0.25, random_state=7)
    assert list(part.test) == list(test) and list(part.train) == list(train)


def test_cleaning_drops_stops_and_spikes_and_zeroes_negative_wellhead_pressure():
    frame = rf.synthetic_log(10)
    frame.loc[0, rf.TARGET] = 0.0
    frame.loc[1, rf.TARGET] = 2500.0
    frame.loc[2, rf.FEATURES[3]] = np.nan
    frame.loc[3, rf.WH_PRESSURE] = -1230.69
    cleaned = rf.clean(frame)
    assert len(cleaned) == 7
    assert cleaned[rf.WH_PRESSURE].min() >= 0


def test_evaluate_scores_the_forest_and_the_benchmarks():
    cleaned = rf.clean(rf.read_log(synthetic_table()))
    items = list(rf.evaluate(cleaned, "depth", 0.2, 20, 3, 1))
    assert [item[0] for item in items[:3]] == ["seed"] * 3
    result = items[-1]
    assert result.seeds == [1, 2, 3] and len(result.forest) == 3
    assert set(result.benchmarks) == {rf.MEAN, rf.MEDIAN, rf.LINEAR, rf.PERSISTENCE}
    assert len(result.depth) == 80 and np.all(np.diff(result.depth) >= 0)
    # The synthetic rate falls smoothly with depth, so the forest beats the training mean.
    assert result.forest[0].mae < result.benchmarks[rf.MEAN].mae


def test_shap_values_add_up_to_the_prediction():
    cleaned = rf.clean(rf.read_log(synthetic_table()))
    inputs = cleaned[rf.FEATURES].to_numpy(float)
    model = rf.fit_forest(inputs, cleaned[rf.TARGET].to_numpy(float), 10, 0)
    values, base = rf.shap_values(model, inputs[:5])
    assert values.shape == (5, 7)
    assert np.allclose(base + values.sum(axis=1), model.predict(inputs[:5]), atol=1e-6)


def test_explain_depth_picks_the_nearest_row():
    cleaned = rf.clean(rf.read_log(synthetic_table()))
    answer = rf.explain_depth(cleaned, 6999.0, n_trees=10)
    assert answer["depth_ft"] == pytest.approx(cleaned[rf.DEPTH].max())
    assert answer["in_test_rows"]
    total = answer["base_value_ft_per_h"] + sum(item["shap_ft_per_h"] for item in answer["contributions"])
    assert total == pytest.approx(answer["predicted_ft_per_h"], abs=1e-6)


@pytest.mark.parametrize(
    "table, message",
    [("a,b\n1,2\n", "no column"), ("\x00\x01", "no column|not readable")],
)
def test_bad_tables_are_refused(table, message):
    with pytest.raises(ValueError, match=message):
        rf.read_log(table)


def test_bad_splits_are_refused():
    with pytest.raises(ValueError, match="split"):
        rf.split_rows(np.arange(100.0), "kfold")
    with pytest.raises(ValueError, match="test_fraction"):
        rf.split_rows(np.arange(100.0), "depth", 0.9)
    with pytest.raises(ValueError, match="at least 50"):
        rf.split_rows(np.arange(10.0), "depth")
