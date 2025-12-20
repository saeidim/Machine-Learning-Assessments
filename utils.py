from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd

def load_and_split_data(test_size=0.3, random_state=42):
    """
    Load the Iris dataset and split into training and test sets.
    """
    iris = load_iris()
    X = iris.data
    y = iris.target

    return train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

def evaluate_model(y_true, y_pred):
    """
    Print and return evaluation metrics.
    """
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True)

    print("Accuracy:", accuracy)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

    return accuracy, pd.DataFrame(report).transpose()
