"""The page of the ROP Prediction FORGE workflow, with the data and settings on the left.

The Evaluate tab runs ``evaluate`` and compares the random forest with simple
benchmarks on held-out rows. The Explain tab runs ``explain`` for one depth.
The Live tab replays the bottom of the well through ``predict_live`` and
scores it with ``score_log``.
"""

import json

import perdlit as pl

import rop_forge as rf
from user_files import read_once
from workflow import evaluate, explain, predict_live, score_log

# --------------------------------------------------------------------- sidebar
data, log, problem = None, None, None
with pl.sidebar:
    pl.header("Drilling log")
    source = pl.radio("Source", ["Utah FORGE well 58-32", "My file"], key="source")
    if source == "My file":
        data = pl.get_data(
            "Processed Pason log", type="json", key="data", help=f"A list of records with the fields {', '.join(rf.REQUIRED)}, one per foot. tools/to_json.py in the workflow's repository makes one from a CSV file."
        )
        if data is not None:
            log, problem = read_once(pl.session_state, data, lambda table: rf.clean(rf.read_log(table)))
    else:
        log = rf.clean(rf.read_log(""))

    pl.header("Test rows")
    split = pl.selectbox(
        "Split",
        ["depth", "random"],
        key="split",
        help="depth holds out the deepest rows as one interval. random draws the test rows at random, as the original notebook does.",
    )
    test_fraction = pl.number_input("Test fraction", 0.05, 0.5, 0.2, 0.05, key="test_fraction")
    upstream_protocol = pl.checkbox(
        "Score as in the original notebook",
        False,
        key="upstream_protocol",
        help="Fits the scaler on all rows. Combined with the random split, it repeats the notebook exactly.",
    )

    pl.header("Random forest")
    n_trees = pl.number_input("Trees", 1, 1000, 100, 10, key="n_trees")
    seeds = pl.number_input("Seeds", 1, 10, 3, 1, key="seeds", help="The forest trains once per seed, and the page shows the range.")
    seed = pl.number_input("First seed", 0, 2**31 - 1, 42, 1, key="seed")
    shap_rows = pl.number_input("Rows for the SHAP ranking", 0, 2000, 200, 50, key="shap_rows")

own = {} if data is None else {"data": data}
common = {**own, "split": split, "test_fraction": test_fraction, "n_trees": n_trees, "seed": seed, "upstream_protocol": upstream_protocol}


def run_line(run: pl.Run, idle: str) -> None:
    """The state of a run in words."""
    if run.state == "running":
        pl.caption("Running. The results fill in as the answers arrive.")
    elif run.state == "error":
        pl.markdown(f"**The run failed.** `{run.error}`")
    elif run.state == "done" and run.started_at and run.finished_at:
        pl.caption(f"Finished in {run.finished_at - run.started_at:.0f} s.")
    elif run.state == "detached":
        pl.caption("The page restarted during this run. Run it again for its results.")
    else:
        pl.caption(idle)


# ------------------------------------------------------------------------ page
pl.title("ROP prediction for Utah FORGE well 58-32")
pl.markdown(
    "A random forest predicts the **rate of penetration** from seven raw drilling parameters, and SHAP values show the "
    "contribution of each parameter to a prediction. The method follows the notebook of Blessing Ekeh."
)
if problem:
    pl.markdown(f"**The file cannot be used.** {problem}")
elif log is None:
    pl.caption("Choose a file with Processed Pason log in the sidebar to begin.")

evaluate_tab, explain_tab, live_tab = pl.tabs(["Evaluate", "Explain one depth", "Live replay"], key="tabs")

with evaluate_tab:
    run = pl.button(
        "Train and score",
        callable=evaluate,
        kwargs={**common, "seeds": seeds, "shap_rows": shap_rows},
        key="evaluate",
        disabled=log is None,
    )
    run_line(run, "A run takes about 20 to 40 seconds with the default settings, most of it for the SHAP values.")
    pl.progress(run, total=seeds + 3, field=2, where=(0, "progress"), label=1, key="evaluate_progress")

    columns = pl.columns(4)
    forest = [(0, "score"), (1, rf.FOREST)]
    columns[0].metric("Forest MAE (ft/h)", run, field=2, fmt=".2f", where=forest)
    columns[1].metric("Forest R²", run, field=4, fmt=".3f", where=forest)
    columns[2].metric("Previous foot MAE (ft/h)", run, field=2, fmt=".2f", where=[(0, "score"), (1, rf.PERSISTENCE)])
    columns[3].metric("Training median MAE (ft/h)", run, field=2, fmt=".2f", where=[(0, "score"), (1, rf.MEDIAN)])
    pl.markdown(
        "On the deepest 20 % of well 58-32, the forest averages an MAE of about 5.2 ft/h and an R² near −0.9 over three "
        "seeds. It beats the training mean, the training median and a linear regression, but it loses clearly to the rate "
        "of the previous foot (MAE 2.2 ft/h, R² 0.48). On a random split the forest reaches the R² of 0.85 of the notebook, "
        "because neighbouring feet are nearly alike and the forest has seen the rows above and below each test row."
    )

    pl.subheader("Scores on the test rows")
    pl.feed(
        run,
        fields=[1, 2, 3, 4],
        labels=["Model", "MAE (ft/h)", "RMSE (ft/h)", "R²"],
        where=(0, "score"),
        height=220,
        key="scores",
        empty="The scores appear after the training.",
    )
    pl.feed(
        run,
        fields=[1, 2, 3, 4],
        labels=["Forest", "MAE (ft/h)", "RMSE (ft/h)", "R²"],
        where=(0, "seed"),
        height=160,
        key="seeds_feed",
        empty="One row per seed.",
    )
    pl.subheader("Rate of penetration over the test depths")
    pl.line_chart(
        run,
        x=2,
        y=[3, 4, 5],
        where=(0, "depth"),
        labels=["Depth (ft)", "ROP (ft/h)"],
        legend=["Actual", "Random forest", "Linear regression"],
        y_scale="log",
        key="track",
    )
    pl.subheader("Mean absolute SHAP value of the inputs")
    pl.bar_chart(run, x=1, y=2, where=(0, "shap"), labels=["Input", "Mean |SHAP| (ft/h)"])

with explain_tab:
    depth_ft = pl.number_input("Depth (ft)", 0.0, 50000.0, 7000.0, 100.0, key="depth_ft")
    answer = pl.button("Explain", callable=explain, kwargs={**common, "depth_ft": depth_ft}, key="explain", disabled=log is None)
    run_line(answer, "An explanation takes about 5 seconds.")
    if answer.state == "done" and answer.outputs:
        result = json.loads(answer.last)
        a, b, c = pl.columns(3)
        a.metric("Depth (ft)", result["depth_ft"], fmt=".1f")
        b.metric("Predicted ROP (ft/h)", result["predicted_ft_per_h"], fmt=".1f")
        c.metric("Actual ROP (ft/h)", result["actual_ft_per_h"], fmt=".1f")
        pl.caption(
            f"Base value {result['base_value_ft_per_h']:.1f} ft/h. "
            + ("This depth belongs to the test rows." if result["in_test_rows"] else "This depth belongs to the training rows, so the forest has seen its rate.")
        )
        pl.bar_chart([(item["input"], item["shap_ft_per_h"]) for item in result["contributions"]], labels=["Input", "SHAP (ft/h)"])
        pl.table(result["contributions"])

with live_tab:
    pl.markdown(
        "The forest trains on the rows above a chosen depth and then predicts the rows below it one by one, as while "
        "drilling ahead. The answers name the input with the largest SHAP contribution to their prediction."
    )
    a, b = pl.columns(2)
    start_ft = a.number_input("Replay from depth (ft)", 0.0, 50000.0, 6000.0, 100.0, key="start_ft")
    step = b.number_input("Keep one row in", 1, 100, 5, 1, key="step")
    rows = rf.stream_rows(log, start_ft, step) if log is not None else []
    scored = rf.stream_rows(log, start_ft, 1, with_rate=True) if log is not None else []
    live = pl.button(
        "Replay",
        callable=predict_live,
        args=[rows],
        kwargs={**own, "n_trees": n_trees, "seed": seed, "train_above_ft": start_ft},
        key="live",
        disabled=not rows,
    )
    run_line(live, f"The replay streams {len(rows)} rows and takes about {max(5, len(rows) // 10)} seconds.")
    pl.line_chart(live, x=0, y=1, labels=["Depth (ft)", "Predicted ROP (ft/h)"], key="live_chart")
    pl.feed(live, fields=[0, 1, 2, 3], labels=["Depth (ft)", "Predicted ROP (ft/h)", "Main driver", "SHAP (ft/h)"], newest_first=True, key="live_feed")
    total = pl.button(
        "Score the replay depths",
        callable=score_log,
        args=[scored],
        kwargs={**own, "n_trees": n_trees, "seed": seed, "train_above_ft": start_ft},
        key="score_log",
        disabled=not scored,
    )
    run_line(total, "Scoring all rows below the depth takes about 5 seconds.")
    if total.state == "done" and total.outputs:
        result = json.loads(total.last)
        a, b, c = pl.columns(3)
        a.metric("Rows", result["rows"])
        b.metric("Forest MAE (ft/h)", result[rf.FOREST]["mae"], fmt=".2f")
        c.metric("Training mean MAE (ft/h)", result[rf.MEAN]["mae"], fmt=".2f")

pl.caption(
    "Data of Utah FORGE well 58-32 from the Geothermal Data Repository of the U.S. Department of Energy, under CC BY 4.0."
)
