from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

def logistic_regression_model(C=1.0, max_iter=200, solver='lbfgs'):
    """
    Logistic Regression model.
    Students are encouraged to modify parameters:
    - C
    - max_iter
    - solver
    """
    return LogisticRegression(
        C=C,
        max_iter=max_iter,
        solver=solver,
        multi_class='auto'
    )

def decision_tree_model(max_depth=3, random_state=42):
    """
    Decision Tree model for comparison.
    Students can modify max_depth.
    """
    return DecisionTreeClassifier(
        max_depth=max_depth,
        random_state=random_state
    )
