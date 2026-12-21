import numpy as np
import pandas as pd

from waferdmaic.secom import ColumnScreen


def test_screen_drops_missing_and_constant_columns():
    X = pd.DataFrame({
        "ok": [1.0, 2.0, 3.0, 4.0],
        "const": [5.0, 5.0, 5.0, 5.0],
        "mostly_missing": [np.nan, np.nan, np.nan, 1.0],
        "const_with_nan": [2.0, np.nan, 2.0, 2.0],
        "half_missing": [1.0, np.nan, 3.0, np.nan],
    })
    s = ColumnScreen(0.5).fit(X)
    assert s.columns_ == ["ok", "half_missing"]
    assert s.n_dropped_missing_ == 1
    assert s.n_dropped_constant_ == 2
    assert s.transform(X).shape == (4, 2)
