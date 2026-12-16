import pytest

from ml.calibrated_predictor import predict_review_calibrated


def test_positive_review():
    result = predict_review_calibrated(
        "The food was delicious and the service was excellent!"
    )

    assert result["sentiment"] == "Positive"
    assert result["label"] == 1


def test_negative_review():
    result = predict_review_calibrated("Terrible food and very rude staff.")

    assert result["sentiment"] == "Negative"
    assert result["label"] == 0


def test_probabilities_sum_to_one():
    result = predict_review_calibrated(
        "The restaurant was good, but the service was slow."
    )

    probabilities = result["probabilities"]

    assert probabilities["negative"] + probabilities["positive"] == pytest.approx(1.0)


def test_predicted_class_probability_is_consistent():
    result = predict_review_calibrated(
        "The food was delicious and the service was excellent!"
    )

    expected_probability = result["probabilities"][
        "positive" if result["label"] == 1 else "negative"
    ]

    assert result["predicted_class_probability"] == pytest.approx(expected_probability)


def test_empty_review():
    with pytest.raises(ValueError, match="cannot be empty"):
        predict_review_calibrated("")


def test_whitespace_review():
    with pytest.raises(ValueError, match="cannot be empty"):
        predict_review_calibrated("   ")


def test_invalid_input():
    with pytest.raises(TypeError, match="must be a string"):
        predict_review_calibrated(123)
