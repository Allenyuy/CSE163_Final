'''
CSE 163
Allen Yan
This tool aims to pre-process the
data of a hydralic machine used for training ml 
models to detect faulty valve cycles.
'''
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import time
import pandas as pd
import plotly.express as px
from statistics import median


def split_valve_data(features):
    """Split cycles into training and test sets stratified by fault status."""
    X = features.drop(columns="valve_condition")
    y = features["valve_condition"] != 100  # True means faulty

    return train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )


def compare_models(features):
    """Compare two models on their ability to detect faulty valve cycles."""
    X_train, X_test, y_train, y_test = split_valve_data(features)

    models = {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression()
        ),
        "Random forest": RandomForestClassifier(random_state=42)
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        print(name)
        print("Accuracy:", round(accuracy_score(y_test, predictions), 3))
        print("Fault recall:", round(recall_score(y_test, predictions), 3))


def compare_features(features):
    """
    Compare random forest accuracy, fault recall, and inference time using
    means, means and standard deviations, and all features.
    """
    X_train, X_test, y_train, y_test = split_valve_data(features)

    feature_sets = [
        ["PS1_mean", "FS1_mean", "TS1_mean"],
        ["PS1_mean", "PS1_std", "FS1_mean", "FS1_std", "TS1_mean", "TS1_std"],
        X_train.columns.tolist(),
    ]

    results = []

    for columns in feature_sets:
        train_data = X_train[columns]
        test_data = X_test[columns]

        model = RandomForestClassifier(random_state=42)
        model.fit(train_data, y_train)

        predictions = model.predict(test_data)

        accuracy = accuracy_score(y_test, predictions)
        recall = recall_score(y_test, predictions)

        times = []

        for _ in range(50):
            start = time.perf_counter()
            model.predict(test_data)
            end = time.perf_counter()

            times.append((end - start) * 1000)

        results.append({
            "Features": len(columns),
            "Accuracy": accuracy,
            "Fault Recall": recall,
            "Inference Time": median(times)
        })

    results = pd.DataFrame(results)
    print(results.round(4))

    plot_feature_performance(results)
    plot_inference_time(results, len(test_data))


def plot_feature_performance(results):
    """
    Plots accuracy and fault recall against feature count.
    """
    fig = px.line(
        results,
        x="Features",
        y=["Accuracy", "Fault Recall"],
        markers=True,
        title="Model Performance vs. Number of Features",
        labels={
            "Features": "Number of Features",
            "value": "Score",
            "variable": "Metric"
        }
    )

    fig.update_xaxes(tickvals=results["Features"])
    fig.update_yaxes(tickformat=".1%")
    fig.write_image("feature_performance.png")
    fig.show()


def plot_inference_time(results, batch_size):
    """
    Plots median inference time against feature count.
    """
    fig = px.line(
        results,
        x="Features",
        y="Inference Time",
        markers=True,
        title="Inference Time vs. Number of Features",
        labels={
            "Features": "Number of Features",
            "Inference Time": f"Median time for {batch_size} predictions (ms)"
        }
    )

    fig.update_xaxes(tickvals=results["Features"])
    fig.write_image("inference_time.png")
    fig.show()
