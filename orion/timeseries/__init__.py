"""ORION time series (Month 2): remaining-useful-life (RUL) prediction on NASA C-MAPSS.

cmapss  loading, operating-condition normalisation (fitted on train only),
        piecewise-linear RUL target, unit-level train/validation split, windows
models  LSTM, temporal CNN (dilated causal convolutions), Transformer encoder;
        all expose ``encode()`` -> fixed-size embedding for multimodal fusion
metrics RMSE and the PHM08 asymmetric scoring function
"""
