# ROP Prediction FORGE

This workflow predicts the rate of penetration (ROP) of a drill bit from seven raw drilling parameters with a random forest, and it explains the predictions with SHAP values. It runs on the processed Pason log of Utah FORGE well 58-32, a geothermal well in granite, which comes with the workflow.

The method comes from the notebook [Explainable-ROP-Prediction-FORGE](https://github.com/Blessing-Ekeh/Explainable-ROP-Prediction-FORGE) by Blessing Ekeh, published under the MIT licence. The original README is kept in `docs/UPSTREAM_README.md`, and the notebooks and figures of the original stay at the root of the repository.

## Method

The log holds one row per foot of depth. The cleaning of the notebook drops rows without penetration and the single row with a rate above 1,000 ft/h, and it sets negative wellhead pressures to zero. The random forest has 100 trees and uses these inputs.

- Depth (ft)
- Weight on bit (klbf)
- Surface torque (psi)
- Rotary speed (rpm)
- Pump pressure (psi)
- Temperature out (degF)
- Flow in (gal/min)

SHAP values split each prediction into a base value and one contribution per input, so that

$$\hat{y}(x) = \phi_0 + \sum_{j=1}^{7} \phi_j(x)$$

where:

- $\hat{y}(x)$ is the predicted rate of penetration of row $x$ in ft/h
- $\phi_0$ is the base value, the mean prediction over the training rows
- $\phi_j(x)$ is the contribution of input $j$ to the prediction of row $x$

## Results

The notebook scores the forest on a random 20 % of the rows and reports an MAE of 8.93 ft/h, an RMSE of 28.45 ft/h and an $R^2$ of 0.8524. The workflow reproduces these three numbers exactly with the option "Score as in the original notebook" and the random split.

Neighbouring feet of a log are nearly alike. With a random split, the forest has seen the rows one foot above and one foot below most test rows, so the random split overstates the accuracy at depths the model has not seen. The default of the workflow therefore holds out the deepest 20 % of the well (6,062 ft to 7,536 ft) as one interval, which is the situation of a model used while drilling ahead.

| Model, deepest 20 % held out | MAE (ft/h) | RMSE (ft/h) | $R^2$ |
| --- | --- | --- | --- |
| Random forest, mean of seeds 42, 43 and 44 | 5.18 | 6.66 | −0.91 |
| Random forest, range over the three seeds | 4.95 to 5.36 | 6.44 to 6.83 | −1.01 to −0.78 |
| Training mean | 34.68 | 35.01 | −51.69 |
| Training median | 10.39 | 11.19 | −4.39 |
| Linear regression on the same inputs | 72.94 | 74.04 | −234.74 |
| Rate of the previous foot | 2.17 | 3.46 | 0.48 |

The forest beats the training mean, the training median and a linear regression on the held-out interval. Its $R^2$ is negative, however, so it predicts the deep interval worse than the mean of that interval would. The rate of the previous foot, which a real-time system also knows, is much more accurate than the forest. On the held-out interval, depth carries almost all of the SHAP importance, because the forest places all deep rows in the leaves of the deepest training rows. These results do not support the use of this model for drilling decisions in unseen rock.

## Operations

- `evaluate` (output stream) trains the forest over several seeds, scores it and the benchmarks on the test rows, streams the predicted and actual rates over the test depths and ranks the inputs by their mean absolute SHAP value.
- `explain` (unary) returns the SHAP contributions to the prediction at one depth as JSON text.
- `score_log` (input stream) scores a forest trained on one log against the rows of another log, sent as a stream.
- `predict_live` (bidirectional) trains a forest on the rows above a chosen depth and answers a stream of sensor rows with the predicted rate and the input with the largest SHAP contribution.

A log of another well can replace the bundled one, as a table with the column names of the processed Pason log. Without one, the operations use the bundled log of well 58-32.

## A file of your own

On the page, choose **My file** and press **Processed Pason log**. The button offers the JSON files of PERD's file manager, and the operations read the chosen one themselves. A file is a list of records with the names of the columns above, such as `[{"Depth(ft)": 1500, "ROP(1 ft)": 61.2, ...}]`. `python tools/to_json.py table.csv` turns a CSV file into one. In a call from Python, pass a connected file as `data`, or CSV text as `table`.

## Run time

On two cores, `evaluate` takes about 25 seconds with the default settings, `explain` about 3 seconds and a live replay of 300 rows about 30 seconds. The worker stays below 600 MB of memory.

## Data

The file `Well_58-32_processed_pason_log.csv` is the processed Pason log of Utah FORGE well 58-32 from the [Geothermal Data Repository](https://gdr.openei.org/files/1113/Well_58-32_processed_pason_log.csv) of the U.S. Department of Energy. Utah FORGE data are published under the Creative Commons Attribution 4.0 licence (CC BY 4.0), and users of the data should credit the Utah FORGE project and the U.S. Department of Energy.

## Credits

- Original notebook and analysis by Blessing Ekeh, MIT licence, copyright (c) 2026 Blessing Ekeh. See `LICENSE`.
- Data from the Utah FORGE project of the U.S. Department of Energy, CC BY 4.0.
