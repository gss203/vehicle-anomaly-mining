from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
# __file__ 是当前文件 tests/conftest.py 的路径。.resolve() 转成绝对路径。
#.parents[0] 是 tests/，.parents[1] 是仓库根 vehicle-anomaly-mining/,这样无论从哪个目录启动 pytest，都能定位到仓库根，不依赖写死的绝对路径。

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
        return pd.DataFrame({**base, **overrides})# {**base, **overrides} 是字典合并：先放 base；同名列会被 overrides 覆盖；未传入的列保留默认值。

    return _make
    
@pytest.fixture
def project_root(monkeypatch):
    monkeypatch.chdir(ROOT)# 测试执行期间把当前工作目录切到仓库根目录。monkeypatch 会在测试结束后自动恢复原来的工作目录，不会污染其他测试。
    return ROOT