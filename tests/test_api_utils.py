from types import SimpleNamespace

import numpy as np
import pytest

from src.api.utils import select_model_features


def test_select_model_features_matches_trained_feature_names():
    processed_features = np.array([[10, 20, 30], [40, 50, 60]])
    model = SimpleNamespace(feature_names_in_=["2", "0"])

    selected_features = select_model_features(processed_features, model)

    assert list(selected_features.columns) == ["2", "0"]
    assert selected_features.to_numpy().tolist() == [[30, 10], [60, 40]]


def test_select_model_features_rejects_unknown_preprocessor_column():
    model = SimpleNamespace(feature_names_in_=["4"])

    with pytest.raises(ValueError, match="do not match"):
        select_model_features(np.array([[1, 2, 3]]), model)


def test_select_model_features_preserves_all_columns_without_feature_names():
    processed_features = np.array([[10, 20]])
    model = SimpleNamespace()

    assert select_model_features(processed_features, model) is processed_features
