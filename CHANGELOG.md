# Changelog

## 0.2.0

- The page takes the user's data from PERD's file manager with **Processed Pason log**, as JSON lists of records, in place of a CSV upload. `tools/to_json.py` makes such a file from CSV.
- `evaluate`, `explain`, `score_log` and `predict_live` accept the file as the new optional parameter `data` and read it from the file manager. Earlier parameters and all answers are unchanged.
- The workflow is built with perd-worker 0.10, so its worker and its page have read-only files, `/tmp` in memory and 50 MiB of scratch disk each.

## 0.1.0

- First version as a PERD workflow, ported from the notebook of Blessing Ekeh on Utah FORGE well 58-32.
- The default scoring holds out the deepest 20 % of the well as one depth interval, and the scaler is fitted on the training rows alone. An option restores the random split and the scaling of the notebook, which reproduces its MAE of 8.93 ft/h and its R² of 0.8524.
- The forest trains over several seeds, and the training mean, the training median, a linear regression and the rate of the previous foot stand beside it as benchmarks.
- Four operations evaluate the forest, explain one depth, score another log and predict a live stream of sensor rows.
- The LightGBM comparison, the latency measurements and the plots of the notebook are left out.
