import pytest

from ml.predictor import predict_review


def test_positive_review():
    result = predict_review("The food was delicious and the service was excellent!")

    assert result["sentiment"] == "Positive"
    assert result["label"] == 1


def test_negative_review():
    result = predict_review(
        "Terrible experience. The food was cold and the staff were rude."
    )

    assert result["sentiment"] == "Negative"
    assert result["label"] == 0


def test_empty_review():
    with pytest.raises(ValueError):
        predict_review("")


def test_whitespace_review():
    with pytest.raises(ValueError):
        predict_review("   ")


def test_invalid_input():
    with pytest.raises(TypeError):
        predict_review(123)
