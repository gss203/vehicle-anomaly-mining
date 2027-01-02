from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def make_df():
    """构造最小车辆时序 DataFrame，可按列名覆盖任意列。"""
    base = {
        "timestamp": [0.0, 0.1, 0.2],
        "speed": [50.0, 50.0, 50.0],
        "accel": [0.0, 0.0, 0.0],
        "steering": [0.0, 0.0, 0.0],
        "lat": [23.0, 23.0, 23.0],
        "lon": [113.0, 113.0, 113.0],
        "front_rel_speed": [50.0, 50.0, 50.0],
        "aeb": [0, 0, 0],
    }

    def _make(**overrides):
        return pd.DataFrame({**base, **overrides})

    return _make
    
@pytest.fixture
def project_root(monkeypatch):
    monkeypatch.chdir(ROOT)
    return ROOT