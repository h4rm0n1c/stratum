import json

import pytest

from stratum.data.calibration_selection import select_calibration_rows


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_balances_sources_and_buckets_and_ignores_registry_order(tmp_path):
    rows = [{"row_id": f"{source}-{i}", "source": source, "bucket": "agentic",
             "input_ids": [i + 1, i + 2]} for source, n in [("majority", 50), ("rare", 3)] for i in range(n)]
    path = tmp_path / "rows.jsonl"
    write(path, rows)
    first, report = select_calibration_rows(path, num_samples=6)
    assert report["counts_by_source"] == {"majority": 3, "rare": 3}
    write(path, rows[::-1])
    second, _ = select_calibration_rows(path, num_samples=6)
    assert [r["row_id"] for r in first] == [r["row_id"] for r in second]
    assert report["rows_eligible"] == 53


def test_redistributes_unused_quota_and_records_exclusions(tmp_path):
    rows = [{"source": "small", "input_ids": [1, 2]}]
    rows += [{"source": "large", "input_ids": [i, i + 1]} for i in range(10)]
    rows += [{"input_ids": list(range(9))}, {"input_ids": [1], "tokenization": {"parity_verified": False}}]
    path = tmp_path / "rows"
    write(path, rows)
    selected, report = select_calibration_rows(path, num_samples=8, max_length=2)
    assert len(selected) == 8
    assert report["counts_by_source"] == {"large": 7, "small": 1}
    assert report["skipped"] == {"too_long": 1, "unverified_tokenization": 1}


def test_no_length_truncation_and_explicit_zero_sample_limit_selects_all(tmp_path):
    path = tmp_path / "rows"
    write(path, [{"input_ids": [1, 2, 3]}])
    with pytest.raises(ValueError, match="no eligible"):
        select_calibration_rows(path, max_length=2)
    selected, report = select_calibration_rows(path, max_length=0, num_samples=0)
    assert selected[0]["input_ids"] == [1, 2, 3]
    assert report["rows_selected"] == 1
