import pytest
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)


@pytest.fixture(scope="module")
def prepared_data(tmp_path_factory):
    dataset = Path("Churn_Modelling.csv").resolve()
    workdir = tmp_path_factory.mktemp("ml_tests")

    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(workdir)
        return prepare_data(str(dataset))


@pytest.fixture(scope="module")
def trained_model(prepared_data):
    x_train, _, y_train, _ = prepared_data
    return train_model(x_train, y_train)


def test_prepare_data(prepared_data):
    x_train, x_test, y_train, y_test = prepared_data

    assert len(x_train) == len(y_train)
    assert len(x_test) == len(y_test)
    assert len(x_train) > 0
    assert len(x_test) > 0
    assert x_train.shape[1] == x_test.shape[1]


def test_train_model(trained_model):
    assert isinstance(trained_model, RandomForestClassifier)
    assert hasattr(trained_model, "classes_")


def test_evaluate_model(trained_model, prepared_data):
    _, x_test, _, y_test = prepared_data

    accuracy = evaluate_model(trained_model, x_test, y_test)

    assert 0 <= accuracy <= 1


def test_save_model(trained_model, tmp_path):
    model_path = tmp_path / "model.joblib"

    save_model(trained_model, str(model_path))

    assert model_path.exists()
    assert model_path.stat().st_size > 0


def test_load_model(trained_model, tmp_path):
    model_path = tmp_path / "model.joblib"

    save_model(trained_model, str(model_path))
    loaded_model = load_model(str(model_path))

    assert isinstance(loaded_model, RandomForestClassifier)


def test_predict(trained_model, prepared_data, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save_model(trained_model)

    _, x_test, _, _ = prepared_data
    predictions = predict(x_test)

    assert len(predictions) == len(x_test)
    assert np.isin(predictions, [0, 1]).all()
