import numpy as np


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
