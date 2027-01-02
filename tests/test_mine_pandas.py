import numpy as np
import pytest

import mine_pandas
import rules


@pytest.mark.parametrize(
    "mask, expected",
    [
        ([False, False, False], 0),
        ([True, True, True], 1),
        ([False, True, True, False, True], 2),
        ([True, False, True, True], 2),
    ],
    ids=["empty", "all-true", "two-blocks", "blocks-at-edges"],
)
def test_count_blocks(mask, expected):
    assert rules.count_blocks(np.array(mask)) == expected


@pytest.mark.parametrize(
    "mask, expected",
    [
        ([False, False, False], []),
        ([True, True, True], [(0, 2)]),
        ([False, True, True, False, True], [(1, 2), (4, 4)]),
        ([True, False, True, True], [(0, 0), (2, 3)]),
    ],
    ids=["empty", "all-true", "two-blocks", "blocks-at-edges"],
)
def test_find_blocks(mask, expected):
    assert mine_pandas.find_blocks(np.array(mask)) == expected


def test_main_all_match(project_root, capsys):
    assert mine_pandas.main() == 0
    out = capsys.readouterr().out
    assert "rows: 98495" in out
    assert "recall: all 100%" in out