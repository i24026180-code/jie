from pathlib import Path

import pandas as pd

from msf_net.features import (
    PATH_A_COLUMNS,
    PATH_B_COLUMNS,
    PATH_C_COLUMNS,
    SEASONAL_COLUMNS,
    engineer_features,
)


def test_demo_feature_dimensions() -> None:
    path = Path("data/demo/demo_multisource_daily.csv")
    frame = pd.read_csv(path)
    engineered = engineer_features(frame)
    assert len(PATH_A_COLUMNS) == 13
    assert len(PATH_B_COLUMNS) == 8
    assert len(PATH_C_COLUMNS) == 4
    assert len(SEASONAL_COLUMNS) == 16
    assert not engineered.empty
    assert engineered[PATH_A_COLUMNS + PATH_B_COLUMNS + PATH_C_COLUMNS].notna().all().all()
