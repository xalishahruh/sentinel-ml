"""Canonical predictor schema and deterministic feature construction."""
import json
from pathlib import Path

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

PREDICTORS = tuple(json.loads(Path(__file__).with_name('schema.json').read_text())[1:-1])
CATEGORICAL_FEATURES = ('proto', 'service')
NUMERIC_FEATURES = tuple(name for name in PREDICTORS if name not in CATEGORICAL_FEATURES)
FORWARD_SHARE = 'forward_packet_share'
PORT_COLUMNS = ('id.orig_p', 'id.resp_p')


def effective_features(engineered=False, feature_policy='all'):
    """Return output feature names for a supported policy."""
    if feature_policy not in ('all', 'no_ports'):
        raise ValueError(f'Unknown feature policy: {feature_policy}')
    names = tuple(name for name in PREDICTORS if feature_policy != 'no_ports' or name not in PORT_COLUMNS)
    return names + ((FORWARD_SHARE,) if engineered else ())


class FeatureBuilder(TransformerMixin, BaseEstimator):
    """Validate and order the 83 predictors, optionally adding forward packet share."""

    # Older serialized transformers predate this parameter.
    feature_policy = 'all'

    def __init__(self, engineered=False, feature_policy='all'):
        self.engineered = engineered
        self.feature_policy = feature_policy

    def fit(self, X, y=None):
        """Validate training columns and return this stateless transformer."""
        self._validate(X)
        effective_features(self.engineered, getattr(self, 'feature_policy', 'all'))
        self.n_features_in_ = len(PREDICTORS)
        self.feature_names_in_ = X.columns.to_numpy(copy=True)
        return self

    def transform(self, X):
        """Return predictors in canonical order and, if requested, packet share."""
        check_is_fitted(self, 'n_features_in_')
        self._validate(X)
        ordered = X.loc[:, list(PREDICTORS)]
        if self.engineered:
            forward = ordered['fwd_pkts_tot']
            total = forward + ordered['bwd_pkts_tot']
            ordered = ordered.assign(**{FORWARD_SHARE: forward.div(total.mask(total == 0)).mask(total == 0, 0)})
        return ordered.loc[:, list(effective_features(self.engineered, getattr(self, 'feature_policy', 'all')))]

    def get_feature_names_out(self, input_features=None):
        """Return canonical output names, including the optional derived feature."""
        check_is_fitted(self, 'n_features_in_')
        return pd.Index(effective_features(self.engineered, getattr(self, 'feature_policy', 'all'))).to_numpy()

    @staticmethod
    def _validate(X):
        if not isinstance(X, pd.DataFrame):
            raise ValueError('Expected a pandas DataFrame of predictors.')
        if X.columns.has_duplicates:
            raise ValueError('Duplicate input columns are not allowed.')
        missing = sorted(set(PREDICTORS) - set(X.columns))
        unexpected = sorted(set(X.columns) - set(PREDICTORS), key=str)
        if missing or unexpected:
            raise ValueError(f'Invalid predictor columns; missing: {missing}; unexpected: {unexpected}.')
