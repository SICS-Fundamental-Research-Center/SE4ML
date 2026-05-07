#!/usr/bin/env python3

import numpy as np
import pandas as pd
import logging
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, f1_score
import warnings

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def compute_model_based_entropy(
    data: pd.DataFrame,
    base_features: list,
    target: str,
    test_size: float = 0.2,
    random_state: int = 42,
    model_type: str = "logistic_regression"
) -> tuple[float, float]:
    """
    Estimate H(Y | R) using model-based method.

    H(Y | R) = -1/N * sum(log q(y | r))

    where:
    - Y is the target column
    - R is the base table (base_features)
    - q(y | r) is the predicted probability of the correct label

    Args:
        data: DataFrame containing the features and target
        base_features: List of base feature column names
        target: Target column name
        test_size: Fraction of data to use for testing
        random_state: Random seed for reproducibility
        model_type: Type of model to use. Options:
            - "logistic_regression" or "lr": LogisticRegression
            - "random_forest" or "rf": RandomForestClassifier
            - "xgboost" or "xgb": XGBoost classifier (requires xgboost)

    Returns:
        Tuple of (entropy, f1_score) where:
        - entropy: Estimated conditional entropy H(Y | R)
        - f1_score: F1-score on the test set
    """
    # Prepare features and target
    visiable_features = [feat for feat in base_features if feat != target]
    X = data[visiable_features].values
    y = data[target].values

    # Handle missing values
    mask = ~pd.isna(X).any(axis=1)
    X = X[mask]
    y = y[mask]

    if len(X) == 0:
        logger.warning("No valid samples after removing NaNs")
        return float('inf'), 0.0

    # Split data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Normalize model_type
    model_type = model_type.lower().strip()
    if model_type in ["lr", "logistic", "logisticregression"]:
        model_type = "logistic_regression"
    elif model_type in ["rf", "randomforest", "random_forest"]:
        model_type = "random_forest"
    elif model_type in ["xgb", "xgboost"]:
        model_type = "xgboost"

    # Initialize model based on model_type
    if model_type == "logistic_regression":
        model = LogisticRegression(max_iter=100, random_state=random_state)
        # Scale features for LR
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        X_train_final = X_train_scaled
        X_test_final = X_test_scaled

    elif model_type == "random_forest":
        model = RandomForestClassifier(
            n_estimators=50,
            max_depth=10,
            min_samples_split=5,
            random_state=random_state,
            n_jobs=-1
        )
        X_train_final = X_train
        X_test_final = X_test

    elif model_type == "xgboost":
        if not XGBOOST_AVAILABLE:
            logger.warning("XGBoost not available, falling back to Random Forest")
            entropy, f1 = compute_model_based_entropy(
                data, base_features, target, test_size, random_state, "random_forest"
            )
            return entropy, f1
        model = xgb.XGBClassifier(
            n_estimators=50,
            max_depth=6,
            learning_rate=0.1,
            random_state=random_state,
            n_jobs=-1,
            eval_metric="logloss"
        )
        X_train_final = X_train
        X_test_final = X_test

    else:
        raise ValueError(f"Unknown model_type: {model_type}. "
                        f"Choose from: logistic_regression, random_forest, xgboost")

    # Train model
    logger.info(f"Training {model_type} model...")
    model.fit(X_train_final, y_train)

    # Get predicted probabilities on test set
    y_pred_proba = model.predict_proba(X_test_final)

    # Compute entropy: -1/N * sum(log q(y | r))
    # where q(y | r) is the probability of the true class
    log_probs = []
    for i, true_label in enumerate(y_test):
        # Get probability of the true class
        true_class_idx = np.where(model.classes_ == true_label)[0]
        if len(true_class_idx) == 0:
            # True class not in model.classes_, use small probability
            prob = 1e-10
        else:
            prob = y_pred_proba[i, true_class_idx[0]]
            # Clip to avoid log(0)
            prob = max(prob, 1e-10)
        log_probs.append(np.log(prob))

    entropy = -np.mean(log_probs)

    # Compute F1-score on test set
    y_pred = model.predict(X_test_final)
    f1 = f1_score(y_test, y_pred, average='weighted')

    logger.info(f"Computed model-based entropy using {model_type}: {entropy:.4f}, F1-score: {f1:.4f}")
    return entropy, f1


def compute_counting_based_entropy(
    data: pd.DataFrame,
    base_features: list,
    target: str,
) -> tuple[float, float]:
    """
    Estimate H(Y | R) using counting-based method.

    H(Y | R) = -sum_{r, y} P(r, y) * log P(y | r)

    where:
    - Y is the target column
    - R is the base table (base_features)
    - P(r, y) is the empirical joint probability
    - P(y | r) is the empirical conditional probability

    This method uses the empirical distribution from the data directly,
    without training a predictive model. For continuous features, values
    are discretized into bins.

    Args:
        data: DataFrame containing the features and target
        base_features: List of base feature column names
        target: Target column name
        test_size: Fraction of data to use for testing (used for consistency
                   with model-based signature, but all data is used here)
        random_state: Random seed for reproducibility (used for discretization)
        model_type: Ignored, kept for signature compatibility

    Returns:
        Tuple of (entropy, f1_score) where:
        - entropy: Estimated conditional entropy H(Y | R)
        - f1_score: Always 1.0 (no prediction to evaluate, kept for compatibility)
    """
    # Prepare features and target
    visible_features = [feat for feat in base_features if feat != target]
    X = data[visible_features].values
    y = data[target].values

    # Handle missing values
    mask = ~pd.isna(X).any(axis=1)
    X = X[mask]
    y = y[mask]

    if len(X) == 0:
        logger.warning("No valid samples after removing NaNs")
        return float('inf'), 0.0

    n_samples = len(X)
    n_features = X.shape[1]

    # For continuous features, discretize them
    # Use a simple binning strategy based on the data type and unique values
    X_discrete = np.zeros_like(X, dtype=object)

    for feat_idx in range(n_features):
        col_data = X[:, feat_idx]
        unique_vals = np.unique(col_data[~pd.isna(col_data)])

        # If few unique values or integer-like, treat as discrete
        if len(unique_vals) <= 10 or (
            np.issubdtype(col_data.dtype, np.integer) and
            len(unique_vals) <= 100
        ):
            X_discrete[:, feat_idx] = col_data
        else:
            # Discretize continuous features into bins
            n_bins = min(10, len(unique_vals))
            # Use quantile-based binning for robustness
            try:
                _, bin_edges = pd.qcut(col_data, q=n_bins, retbins=True, duplicates='drop')
                bin_indices = pd.cut(col_data, bins=bin_edges, include_lowest=True, labels=False)
                X_discrete[:, feat_idx] = bin_indices.astype(str)
            except Exception:
                # Fallback to equal-width binning
                _, bin_edges = pd.cut(col_data, bins=n_bins, retbins=True, duplicates='drop')
                bin_indices = pd.cut(col_data, bins=bin_edges, include_lowest=True, labels=False)
                X_discrete[:, feat_idx] = bin_indices.astype(str)

    # Convert target to string for consistency
    y_str = y.astype(str)

    # Count occurrences of each (r, y) pair
    # Create a combined key for each row
    row_keys = []
    for i in range(n_samples):
        feature_key = tuple(X_discrete[i])
        target_val = y_str[i]
        row_keys.append((feature_key, target_val))

    # Count (r, y) pairs
    from collections import Counter
    joint_counts = Counter(row_keys)

    # Count r values
    r_counts = Counter()
    for (r_key, _), count in joint_counts.items():
        r_counts[r_key] += count

    # Compute conditional entropy
    # H(Y | R) = -sum_{r, y} P(r, y) * log P(y | r)
    entropy = 0.0
    epsilon = 1e-10  # Small value to avoid log(0)

    for (r_key, y_val), joint_count in joint_counts.items():
        # P(r, y) = count(r, y) / N
        p_joint = joint_count / n_samples

        # P(y | r) = count(r, y) / count(r)
        p_cond = joint_count / r_counts[r_key]

        # Contribution to entropy: -P(r, y) * log P(y | r)
        p_cond_safe = max(p_cond, epsilon)
        entropy -= p_joint * np.log(p_cond_safe)

    logger.info(f"Computed counting-based entropy: {entropy:.4f}")
    return entropy, 1.0


def compute_entropy(
    method: str,
    data: pd.DataFrame,
    base_features: list,
    target: str,
    test_size: float = 0.2,
    random_state: int = 42,
    model_type: str = "logistic_regression"
) -> tuple[float, float]:

    if method == "model":
        return compute_model_based_entropy(
            data=data,
            base_features=base_features,
            target=target,
            test_size=test_size,
            random_state=random_state,
            model_type=model_type
        )
    elif method == "counting":
        return compute_counting_based_entropy(
            data=data,
            base_features=base_features,
            target=target
        )
    else:
        raise ValueError(f"Unknown method: {method}. Choose 'model' or 'counting'.")


def compute_entropy_reduction(
    data: pd.DataFrame,
    base_features: list,
    new_feature: str,
    target: str,
    test_size: float = 0.2,
    random_state: int = 42,
    model_type: str = "logistic_regression",
) -> float:
    """
    Compute entropy reduction: H(Y | R) - H(Y | R, B)

    where:
    - Y is the target column
    - R is the base table (base_features)
    - B is the new feature

    A higher value indicates the new feature provides more information
    about the target.

    Args:
        data: DataFrame containing the features and target
        base_features: List of base feature column names
        new_feature: New feature column name to evaluate
        target: Target column name
        test_size: Fraction of data to use for testing
        random_state: Random seed for reproducibility
        model_type: Type of model to use (logistic_regression, random_forest, xgboost)

    Returns:
        Entropy reduction (positive means new feature is informative)
    """

    method = "model"

    # Compute H(Y | R) - entropy without new feature
    h_y_given_r, f1_given_r = compute_entropy(
        method=method,
        data=data,
        base_features=base_features,
        target=target,
        test_size=test_size,
        random_state=random_state,
        model_type=model_type
    )

    # Compute H(Y | R, B) - entropy with new feature
    base_with_new = base_features + [new_feature]
    h_y_given_r_b, f1_given_r_b = compute_entropy(
        method=method,
        data=data,
        base_features=base_with_new,
        target=target,
        test_size=test_size,
        random_state=random_state,
        model_type=model_type
    )

    # Entropy reduction
    delta_h = h_y_given_r - h_y_given_r_b
    logger.info(f"h_y_given_r: {h_y_given_r:.4f}, h_y_given_r_b: {h_y_given_r_b:.4f}, f1_given_r: {f1_given_r:.4f}, f1_given_r_b: {f1_given_r_b:.4f}, delta_h: {delta_h:.4f}.")
    return delta_h


def rank_features_by_entropy_reduction(
    data: pd.DataFrame,
    base_features: list,
    candidate_features: list,
    target: str,
    test_size: float = 0.3,
    random_state: int = 42,
    model_type: str = "logistic_regression"
) -> list[tuple[str, float]]:
    """
    Rank candidate features by their entropy reduction.

    Args:
        data: DataFrame containing the features and target
        base_features: List of base feature column names
        candidate_features: List of candidate feature column names to rank
        target: Target column name
        test_size: Fraction of data to use for testing
        random_state: Random seed for reproducibility
        model_type: Type of model to use (logistic_regression, random_forest, xgboost)

    Returns:
        List of tuples (feature_name, entropy_reduction) sorted by
        entropy_reduction in descending order
    """
    results = []
    total = len(candidate_features)

    for i, feat in enumerate(candidate_features):
        try:
            delta_h = compute_entropy_reduction(
                data=data,
                base_features=base_features,
                new_feature=feat,
                target=target,
                test_size=test_size,
                random_state=random_state,
                model_type=model_type
            )
            results.append((feat, delta_h))
            logger.info(f"Computed entropy reduction for {feat} ({i+1}/{total}): {delta_h:.4f}")
        except Exception as e:
            logger.warning(f"Failed to compute entropy reduction for {feat}: {e}")
            results.append((feat, -float('inf')))  # Rank failed features last

    # Sort by entropy reduction (descending)
    results.sort(key=lambda x: x[1], reverse=True)
    return results
