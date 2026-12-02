import pytest

from stratum.data.training_validation import validate_training_record


def test_accepts_legacy_masked_causal_supervision():
    validate_training_record({"input_ids": [1, 2, 3], "labels": [-100, -100, 3]})


@pytest.mark.parametrize("row,reason", [
    ({"tokenization": {"purpose": "inspection_calibration"}}, "calibration"),
    ({"normalization": {"training_ready": False}}, "normalized evidence"),
    ({"input_ids": [1, 2], "labels": [-100, -100]}, "no predicted"),
    ({"input_ids": [1, 2], "labels": [1, -100]}, "causal shifting"),
    ({"input_ids": [1, 2], "labels": [2]}, "aligned lists"),
    ({"input_ids": [1, 2], "labels": [-100, 2], "attention_mask": [1, 0]}, "padding"),
    ({"input_ids": [1, -2], "labels": [-100, 2]}, "nonnegative"),
])
def test_refuses_untrainable_or_corrupted_records(row, reason):
    with pytest.raises(ValueError, match=reason):
        validate_training_record(row)
