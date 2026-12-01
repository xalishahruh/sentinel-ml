"""Build model-specific preprocessing for the canonical predictor schema."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sentinel_ml.features import CATEGORICAL_FEATURES, effective_features


def make_preprocessor(model, engineered=False, feature_policy='all'):
    """Return an unfitted transformer for logistic, random_forest, or hist_gradient_boosting.

    Fit it only on training rows after FeatureBuilder with the same engineered setting.
    Histogram gradient boosting requires dense input; other models use the natural
    ColumnTransformer representation determined by sparsity.
    """
    if model not in ('logistic', 'random_forest', 'hist_gradient_boosting'):
        raise ValueError('Unknown model; choose logistic, random_forest, or hist_gradient_boosting.')
    numeric = [('impute', SimpleImputer(strategy='median', keep_empty_features=True))]
    if model == 'logistic':
        numeric.append(('scale', StandardScaler()))
    categorical = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent', keep_empty_features=True)),
        ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=model != 'hist_gradient_boosting')),
    ])
    columns = [name for name in effective_features(engineered, feature_policy) if name not in CATEGORICAL_FEATURES]
    return ColumnTransformer([
        ('numeric', Pipeline(numeric), columns),
        ('categorical', categorical, list(CATEGORICAL_FEATURES)),
    ])
