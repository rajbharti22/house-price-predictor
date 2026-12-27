import pandas as pd
import pytest

from src.models.train_model import _select_features


def test_select_features_uses_configured_rfe_columns_in_order():
    data = pd.DataFrame(
        {
            "0": [1, 2],
            "1": [3, 4],
            "2": [5, 6],
            "price": [10, 20],
        }
    )

    features = _select_features(
        data,
        "price",
        {"feature_sets": {"rfe": ["2", "0"]}},
    )

    assert list(features.columns) == ["2", "0"]


def test_select_features_keeps_all_features_without_rfe_config():
    data = pd.DataFrame({"0": [1], "1": [2], "price": [3]})

    features = _select_features(data, "price", {})

    assert list(features.columns) == ["0", "1"]


def test_select_features_rejects_missing_configured_column():
    data = pd.DataFrame({"0": [1], "price": [2]})

    with pytest.raises(ValueError, match="missing from the dataset"):
        _select_features(data, "price", {"feature_sets": {"rfe": ["1"]}})
