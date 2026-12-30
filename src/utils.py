import numpy as np
import pandas as pd


def calculate_target_weights(training_targets, targets):
    """Calculate the official target weights from labelled training data."""

    label_counts = training_targets[targets].count().astype(float)

    target_ranges = (
        training_targets[targets].max()
        - training_targets[targets].min()
    ).astype(float)

    if (label_counts <= 0).any():
        raise ValueError("Every target must have at least one training label.")

    if (target_ranges <= 0).any():
        raise ValueError("Every target must have a positive training range.")

    inverse_sqrt_counts = np.sqrt(1.0 / label_counts)

    number_of_targets = len(targets)

    normalized_label_weights = (
        number_of_targets
        * inverse_sqrt_counts
        / inverse_sqrt_counts.sum()
    )

    return normalized_label_weights / target_ranges


def calculate_official_wmae(y_true, y_pred, weights, targets):
    """Calculate the competition weighted Mean Absolute Error."""

    y_pred = y_pred[targets].reindex(y_true.index)

    absolute_errors = (y_true[targets] - y_pred).abs()

    weighted_errors = absolute_errors.mul(
        weights,
        axis="columns"
    )

    per_polymer_error = weighted_errors.sum(axis=1)

    return float(per_polymer_error.mean())


def summarise_errors(y_true, y_pred, weights, targets):
    """
    Break the wMAE down by target.

    "Weighted MAE" is the error of one labelled value in competition units.
    "Contribution" also counts how many validation polymers have the label;
    the contributions add up to the wMAE.
    """

    rows = {}
    for target in targets:
        labelled = y_true[target].notna()
        mae = (y_true.loc[labelled, target] - y_pred.loc[labelled, target]).abs().mean()
        rows[target] = {
            "Labels": int(labelled.sum()),
            "MAE": mae,
            "Weighted MAE": weights[target] * mae,
            "Contribution": weights[target] * mae * labelled.mean()
        }

    return pd.DataFrame(rows).T.astype({"Labels": int})


def calculate_balanced_score(y_true, y_pred, weights, targets):
    """Average the weighted MAE over targets, so each property counts equally."""

    summary = summarise_errors(y_true, y_pred, weights, targets)
    return float(summary["Weighted MAE"].mean())


def save_submission(ids, predictions, targets, path):
    """Validate the predictions and write them in the competition format."""

    submission = predictions[targets].reset_index(drop=True)
    submission.insert(0, "id", ids.to_numpy())

    if submission.isna().any().any():
        raise ValueError("The submission contains missing predictions.")

    submission.to_csv(path, index=False)
    return submission
