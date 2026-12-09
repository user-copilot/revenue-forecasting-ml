"""
Ridge Regression model with StandardScaler pipeline.

Implements Ridge regression for time series forecasting using scikit-learn Pipeline.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from demand_forecast.config import config
from demand_forecast.data.features import prepare_future_features


def _validate_training_data(X: pd.DataFrame, y: pd.Series, min_rows: int) -> None:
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
    if len(X) < min_rows:
        raise ValueError(f"At least {min_rows} training rows are required")


class RidgeForecaster:
    """
    Ridge Regression forecaster with built-in scaling and cross-validated alpha.

    Uses expanding TimeSeriesSplit CV to select alpha. Scaling is fitted
    inside each CV training fold through the searched Pipeline.
    """

    def __init__(
        self,
        alphas: list[float] | None = None,
        cv: int = 3,
        random_state: int = 42,
    ):
        """
        Initialize Ridge forecaster.

        Args:
            alphas: List of alpha values to try. Defaults to config.
            cv: Number of expanding time-series validation splits.
            random_state: Random state for reproducibility.
        """
        if alphas is None:
            alphas = config.models.ridge_alphas

        if isinstance(cv, bool) or not isinstance(cv, int) or cv < 2:
            raise ValueError("cv must be an integer of at least 2")
        if not alphas or any(not np.isfinite(alpha) or alpha <= 0 for alpha in alphas):
            raise ValueError("alphas must contain positive finite values")

        self.alphas = list(alphas)
        self.cv = cv
        self.random_state = random_state
        self.pipeline: Pipeline | None = None
        self.is_fitted = False
        self.feature_names: list[str] | None = None

    def _create_pipeline(self) -> Pipeline:
        """Create a pipeline whose scaler is fitted separately in every CV fold."""
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge()),
            ]
        )

    def _create_search(self) -> GridSearchCV:
        """Create leakage-safe expanding-window hyperparameter search."""
        return GridSearchCV(
            estimator=self._create_pipeline(),
            param_grid={"ridge__alpha": self.alphas},
            scoring="neg_mean_absolute_error",
            cv=TimeSeriesSplit(n_splits=self.cv),
            refit=True,
            n_jobs=None,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RidgeForecaster":
        """
        Fit the Ridge model.

        Args:
            X: Feature matrix
            y: Target values

        Returns:
            Self for chaining.
        """
        _validate_training_data(X, y, self.cv + 1)
        candidate_search = self._create_search()
        candidate_search.fit(X, y)
        self.pipeline = candidate_search.best_estimator_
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

        pipeline = self._require_pipeline()
        assert self.feature_names is not None
        # Ensure columns match training
        X = X.reindex(columns=self.feature_names, fill_value=0)
        return np.asarray(pipeline.predict(X), dtype=float)

    def _require_pipeline(self) -> Pipeline:
        """Return the fitted pipeline or raise a clear state error."""
        if not self.is_fitted or self.pipeline is None:
            raise ValueError("Model must be fitted before this operation")
        return self.pipeline

    def get_best_alpha(self) -> float:
        """Get the best alpha selected by CV."""
        pipeline = self._require_pipeline()
        return float(pipeline.named_steps["ridge"].alpha)

    def get_coefficients(self) -> pd.Series:
        """Get model coefficients (on scaled features)."""
        pipeline = self._require_pipeline()
        assert self.feature_names is not None
        coef = pipeline.named_steps["ridge"].coef_
        return pd.Series(coef, index=self.feature_names)

    def get_feature_importance(self) -> pd.Series:
        """Get absolute coefficient values as feature importance."""
        coef = self.get_coefficients()
        return coef.abs().sort_values(ascending=False)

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
            next_pred = float(self.predict(future_features)[0])
            predictions.append(next_pred)

            history_row = future_row.copy()
            history_row[target_col] = next_pred
            history_row["is_historical"] = 1
            history_row["is_forecast"] = 0
            current_history = pd.concat([current_history, history_row], ignore_index=True)

        return np.array(predictions)
