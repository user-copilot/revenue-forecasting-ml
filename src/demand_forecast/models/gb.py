"""
Gradient Boosting Regressor model for demand forecasting.

Uses scikit-learn's GradientBoostingRegressor with configured parameters.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from demand_forecast.config import config
from demand_forecast.data.features import prepare_future_features


def _validate_training_data(X: pd.DataFrame, y: pd.Series) -> None:
    """Validate numeric, finite, aligned training data before fitting."""
    if X.empty or X.shape[1] == 0:
        raise ValueError("X must contain at least one row and one feature")
    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of rows")
    if not X.columns.is_unique:
        raise ValueError("Feature column names must be unique")
    try:
        features = X.to_numpy(dtype=float)
        target = y.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Training features and target must be numeric") from exc
    if not np.isfinite(features).all() or not np.isfinite(target).all():
        raise ValueError("Training features and target must contain only finite values")


class GBForecaster:
    """
    Gradient Boosting Regressor for time series forecasting.

    Uses configured parameters from config. No internal scaling needed
    as tree-based models are scale-invariant.
    """

    def __init__(
        self,
        params: dict | None = None,
        random_state: int = 42,
    ):
        """
        Initialize Gradient Boosting forecaster.

        Args:
            params: Model parameters. Defaults to config.
            random_state: Random state for reproducibility.
        """
        if params is None:
            params = config.models.gb_params.copy()
        else:
            params = params.copy()

        params.setdefault("random_state", random_state)

        self.params = params
        self.model: GradientBoostingRegressor | None = None
        self.is_fitted = False
        self.feature_names: list[str] | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GBForecaster":
        """
        Fit the Gradient Boosting model.

        Args:
            X: Feature matrix
            y: Target values

        Returns:
            Self for chaining.
        """
        _validate_training_data(X, y)
        candidate = GradientBoostingRegressor(**self.params)
        candidate.fit(X, y)
        self.model = candidate
        self.feature_names = list(X.columns)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions on new data.

        Args:
            X: Feature matrix for prediction

        Returns:
            Predicted values.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        model = self._require_model()
        assert self.feature_names is not None
        # Ensure columns match training
        X = X.reindex(columns=self.feature_names, fill_value=0)
        return np.asarray(model.predict(X), dtype=float)

    def _require_model(self) -> GradientBoostingRegressor:
        """Return the fitted model or raise a clear state error."""
        if not self.is_fitted or self.model is None:
            raise ValueError("Model must be fitted before this operation")
        return self.model

    def get_feature_importance(self) -> pd.Series:
        """Get feature importance from the fitted model."""
        model = self._require_model()
        assert self.feature_names is not None
        importance = model.feature_importances_
        return pd.Series(importance, index=self.feature_names).sort_values(ascending=False)

    def get_params(self) -> dict:
        """Get model parameters."""
        return self.params.copy()

    def predict_recursive(
        self,
        horizon: int,
        history_df: pd.DataFrame,
        target_col: str = "total_revenue",
        future_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        """
        Recursively predict multiple steps using supplied future driver rows.

        Args:
            horizon: Number of steps to predict
            history_df: Historical data with target values
            target_col: Target column name
            future_df: Future rows containing known calendar and business drivers.
                       Target values are ignored and never used as features.

        Returns:
            Array of predictions for each step.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        if future_df is None:
            raise ValueError("future_df is required for recursive forecasting")
        if horizon < 1 or horizon > len(future_df):
            raise ValueError("Forecast horizon must fit within available future rows")

        predictions = []
        current_history = history_df.copy()

        for step in range(horizon):
            future_row = future_df.iloc[[step]].copy()
            future_row[target_col] = np.nan
            future_row["is_historical"] = 0
            future_row["is_forecast"] = 1

            future_features, _ = prepare_future_features(current_history, future_row, target_col)
            next_pred = self.predict(future_features)
            prediction = float(next_pred[0])
            predictions.append(prediction)

            history_row = future_row.copy()
            history_row[target_col] = prediction
            history_row["is_historical"] = 1
            history_row["is_forecast"] = 0
            current_history = pd.concat([current_history, history_row], ignore_index=True)

        return np.array(predictions)
