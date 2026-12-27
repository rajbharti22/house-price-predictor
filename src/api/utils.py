import pandas as pd


def select_model_features(processed_features, model):
    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is None:
        return processed_features

    try:
        feature_indices = [int(feature_name) for feature_name in feature_names]
    except (TypeError, ValueError) as error:
        raise ValueError("Model feature names must be numeric preprocessor column indices") from error

    if any(index < 0 or index >= processed_features.shape[1] for index in feature_indices):
        raise ValueError("Model feature names do not match the preprocessor output columns")

    return pd.DataFrame(
        processed_features[:, feature_indices],
        columns=feature_names,
    )
