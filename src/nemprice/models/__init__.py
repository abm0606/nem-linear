"""Models. All share one interface so the backtest can run any of them:

    model = SomeModel(...)          # hyper-parameters only
    model.fit(train_df)             # learns from rows of the feature table; returns self
    model.predict(test_df)          # -> np.ndarray, one value per row, on the asinh (y) scale

Extra methods where supported:
    predict_quantiles(df) -> (n_rows, n_quantiles) array, asinh scale, sorted along axis 1
    predict_proba(df)     -> (n_rows,) array of spike probabilities

See naive.py for a complete, minimal example of the interface.
"""
