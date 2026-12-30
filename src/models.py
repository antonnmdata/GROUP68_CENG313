from itertools import product

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.compose import (
    ColumnTransformer, TransformedTargetRegressor, make_column_selector
)
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


def build_decision_tree_model():
    """
    Build the Decision Tree baseline used in Assignment 1.
    """

    return make_pipeline(
        SimpleImputer(strategy="median"),
        DecisionTreeRegressor(
            max_depth=5,
            min_samples_leaf=5,
            random_state=42
        )
    )


# ---------------------------------------------------------------------------
# Assignment 2: improved models
# ---------------------------------------------------------------------------

def descriptor_columns_only():
    """Impute the descriptor columns and drop the fingerprint columns."""

    return ColumnTransformer([(
        "descriptors",
        SimpleImputer(strategy="median"),
        make_column_selector(pattern=r"^(?!fp_)")
    )])


def build_lightgbm(target):
    """
    Gradient-boosted trees on descriptors + fingerprint.

    FFV has about ten times more labels than the other targets, so it can
    support larger trees and more boosting rounds. The L1 objective matches
    the competition metric, which is based on absolute errors.
    """

    large_target = target == "FFV"

    return LGBMRegressor(
        objective="l1",
        n_estimators=1500 if large_target else 600,
        num_leaves=31 if large_target else 15,
        learning_rate=0.03,
        min_child_samples=10,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.3,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )


def build_svr(target):
    """
    RBF support vector regression on scaled descriptors.

    The small targets use a smoother kernel (small gamma) to limit
    overfitting. The target is standardised so that epsilon has the same
    meaning for every property.
    """

    kernel_settings = (
        {"C": 5, "gamma": "scale"} if target == "FFV"
        else {"C": 10, "gamma": 0.001}
    )

    return TransformedTargetRegressor(
        regressor=make_pipeline(
            descriptor_columns_only(),
            VarianceThreshold(1e-6),
            StandardScaler(),
            SVR(epsilon=0.05, **kernel_settings)
        ),
        transformer=StandardScaler()
    )


def build_extra_trees(target):
    """Extremely randomised trees on descriptors (same settings for all targets)."""

    return make_pipeline(
        descriptor_columns_only(),
        ExtraTreesRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            max_features=0.3,
            random_state=42,
            n_jobs=-1
        )
    )


MODEL_BUILDERS = {
    "LightGBM": build_lightgbm,
    "SVR": build_svr,
    "ExtraTrees": build_extra_trees
}


def out_of_fold_predictions(build_model, X, y, groups, n_splits=5):
    """
    Predict every row with a model that never saw it, nor a stereoisomer of
    it. `build_model` is a function without arguments returning a new model.
    """

    predictions = np.zeros(len(y))
    folds = GroupKFold(n_splits=n_splits, shuffle=True, random_state=42)

    for fit_rows, held_out_rows in folds.split(X, y, groups):
        model = build_model()
        model.fit(X.iloc[fit_rows], y.iloc[fit_rows])
        predictions[held_out_rows] = model.predict(X.iloc[held_out_rows])

    return predictions


def find_blend_weights(oof_predictions, y, step=0.1):
    """
    Try every combination of non-negative weights that sum to one and return
    the one with the lowest out-of-fold MAE.
    """

    names = list(oof_predictions.columns)
    matrix = oof_predictions.to_numpy()
    ticks = round(1 / step)
    best_mae, best_weights = np.inf, None

    for combination in product(range(ticks + 1), repeat=len(names)):
        if sum(combination) != ticks:
            continue
        weights = np.array(combination) / ticks
        mae = np.abs(matrix @ weights - y.to_numpy()).mean()
        if mae < best_mae:
            best_mae, best_weights = mae, weights

    return dict(zip(names, best_weights)), best_mae


def fit_predict_blend(target, blend_weights, X_train, y_train, X_test):
    """Fit the models with non-zero weight and return the blended prediction."""

    prediction = np.zeros(len(X_test))
    fitted_models = {}

    for name, weight in blend_weights.items():
        if weight == 0:
            continue
        model = MODEL_BUILDERS[name](target)
        model.fit(X_train, y_train)
        prediction += weight * model.predict(X_test)
        fitted_models[name] = model

    return prediction, fitted_models
