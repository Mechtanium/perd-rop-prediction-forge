# Changelog

## 0.1.0

- First version as a PERD workflow, ported from the notebook of Blessing Ekeh on Utah FORGE well 58-32.
- The default scoring holds out the deepest 20 % of the well as one depth interval, and the scaler is fitted on the training rows alone. An option restores the random split and the scaling of the notebook, which reproduces its MAE of 8.93 ft/h and its R² of 0.8524.
- The forest trains over several seeds, and the training mean, the training median, a linear regression and the rate of the previous foot stand beside it as benchmarks.
- Four operations evaluate the forest, explain one depth, score another log and predict a live stream of sensor rows.
- The LightGBM comparison, the latency measurements and the plots of the notebook are left out.
