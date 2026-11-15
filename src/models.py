from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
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
