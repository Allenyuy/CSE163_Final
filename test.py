'''
Tests for the sensor data preparation and valve analysis functions.
'''
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import pandas as pd
from analysis import compare_features, compare_models
from eda import get_size, extract_features


def test_get_size():
    """
    Tests whether get_size returns correct dimensions.
    """
    data = pd.DataFrame({
        "A": [1, 2, 3],
        "B": [4, 5, 6]
    })

    assert get_size(data) == (3, 2)


def test_extract_features():
    """
    Tests feature extraction using known measurements.
    """
    data = pd.DataFrame({
        0: [2, 10],
        1: [4, 10],
        2: [6, 10]
    })

    result = extract_features(data, "PS1")

    assert result.loc[0, "PS1_mean"] == 4
    assert result.loc[0, "PS1_std"] == 2
    assert result.loc[0, "PS1_max"] == 6

    assert result.loc[1, "PS1_mean"] == 10
    assert result.loc[1, "PS1_std"] == 0
    assert result.loc[1, "PS1_max"] == 10


def make_valve_features():
    """Make 40 cycles where only peak pressure distinguishes the 10 faults."""
    features = pd.DataFrame(index=range(40))
    for sensor in ("PS1", "FS1", "TS1"):
        features[sensor + "_mean"] = 10
        features[sensor + "_std"] = 2
        features[sensor + "_max"] = 14
    features["PS1_max"] = [14] * 30 + [20] * 10
    features["valve_condition"] = [100] * 30 + [80] * 10
    return features


def test_compare_models():
    """Both models should identify every fault using peak pressure."""
    output = StringIO()
    with redirect_stdout(output):
        compare_models(make_valve_features())

    for name in ("Logistic regression", "Random forest"):
        assert f"{name}\nAccuracy: 1.0\nFault recall: 1.0" in output.getvalue()


def test_compare_features():
    """Check that peak pressure reveals the hidden faults."""
    with patch("analysis.plot_feature_performance") as performance_plot, \
            patch("analysis.plot_inference_time") as timing_plot:
        compare_features(make_valve_features())

    performance_plot.assert_called_once()
    results = performance_plot.call_args.args[0]
    assert results["Features"].tolist() == [3, 6, 9]
    assert results["Accuracy"].tolist() == [0.75, 0.75, 1.0]
    assert results["Fault Recall"].tolist() == [0.0, 0.0, 1.0]
    assert (results["Inference Time"] > 0).all()
    timing_plot.assert_called_once_with(results, 8)


def main():
    test_get_size()
    test_extract_features()
    test_compare_models()
    test_compare_features()

    print("All tests passed!")


if __name__ == "__main__":
    main()
