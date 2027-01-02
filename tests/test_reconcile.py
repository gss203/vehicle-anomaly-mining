import mine_sql
import reconcile


def test_reconcile_match(project_root, capsys):
    assert reconcile.main() == 0
    out = capsys.readouterr().out
    assert "A/B MATCH: 0 diff rows" in out


def test_reconcile_detects_injected_mismatch(project_root, monkeypatch, capsys):
    broken_sql = mine_sql.RULE5_SQL.replace("dt < 0", "dt < -0.2")
    broken_rules = list(mine_sql.RULES_SQL)
    broken_rules[4] = ("时间戳乱序", broken_sql, ())
    monkeypatch.setattr(mine_sql, "RULES_SQL", broken_rules)

    assert reconcile.main() == 1
    out = capsys.readouterr().out
    assert "A/B MISMATCH: 10 diff rows" in out
    assert "时间戳乱序" in out
    assert "row_id=6235" in out