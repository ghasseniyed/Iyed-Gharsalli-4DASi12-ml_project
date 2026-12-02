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


def test_prepare_data_missing_file(tmp_path):
    missing_file = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        prepare_data(str(missing_file))


def test_train_model_empty_data():
    x_train = np.empty((0, 10))
    y_train = np.array([])

    with pytest.raises(ValueError):
        train_model(x_train, y_train)


def test_evaluate_model_invalid_dimensions(trained_model, prepared_data):
    _, x_test, _, y_test = prepared_data

    with pytest.raises(ValueError):
        evaluate_model(
            trained_model,
            x_test,
            y_test.iloc[:-1],
        )


def test_save_model_invalid_path(trained_model, tmp_path):
    invalid_path = tmp_path / "missing_folder" / "model.joblib"

    with pytest.raises(FileNotFoundError):
        save_model(trained_model, str(invalid_path))


def test_load_model_missing_file(tmp_path):
    missing_model = tmp_path / "missing_model.joblib"

    with pytest.raises(FileNotFoundError):
        load_model(str(missing_model))


def test_predict_invalid_features(trained_model, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    save_model(trained_model)

    invalid_features = np.zeros((1, trained_model.n_features_in_ + 1))

    with pytest.raises(ValueError):
        predict(invalid_features)
