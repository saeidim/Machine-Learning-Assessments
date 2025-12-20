from utils import load_and_split_data, evaluate_model
from models import logistic_regression_model, decision_tree_model

def run_logistic_regression():
    print("\n=== Logistic Regression Model ===")

    # Load data
    X_train, X_test, y_train, y_test = load_and_split_data()

    # Create model (students modify parameters here or in models.py)
    model = logistic_regression_model(
        C=1.0,
        max_iter=200,
        solver='lbfgs'
    )

    # Train
    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_test)

    # Evaluate
    evaluate_model(y_test, predictions)

def run_decision_tree():
    print("\n=== Decision Tree Model ===")

    # Load data
    X_train, X_test, y_train, y_test = load_and_split_data()

    # Create model
    model = decision_tree_model(max_depth=3)

    # Train
    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_test)

    # Evaluate
    evaluate_model(y_test, predictions)

if __name__ == "__main__":
    run_logistic_regression()
    run_decision_tree()
