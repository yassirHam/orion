import json

import pytest

from scripts.evaluate_run import baseline, evaluate


def test_operating_point_and_bootstrap():
    rows = [dict(path=str(i), y_true=i, y_pred=i, score_defective=i, defect_type="dent")
            for i in range(2)]
    metrics = baseline(rows, 42)
    assert metrics["recall.dent"] == metrics["f1_low"] == metrics["f1_high"] == 1
    assert metrics["brier"] == metrics["false_alarm_rate"] == 0
    with pytest.raises(ValueError):
        baseline(rows * 2, 42)
    with pytest.raises(ValueError):
        baseline(rows[:1], 42)


def test_research_summary(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    for value in [0.92, None, float("nan")]:
        summary = {"mean": {"rgb.image_auroc": {"mean": value, "n": 3}}}
        (tmp_path / "summary.json").write_text(json.dumps(summary))
        if value == .92:
            assert evaluate(tmp_path) == {"rgb.image_auroc": .92, "rgb.image_auroc.n": 3}
        else:
            with pytest.raises(ValueError):
                evaluate(tmp_path)
