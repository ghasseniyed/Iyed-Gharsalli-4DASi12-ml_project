import pandas as pd
from prefect.cache_policies import NO_CACHE
from pathlib import Path
import argparse
import subprocess  # nosec B404
import sys

from prefect import task, flow

from model_pipeline import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model,
    predict,
)

CODE_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "deploiement_prefect.py",
    "webhook_api.py",
    "test_model_pipeline.py",
]


@task(
    name="Pull project from GitHub",
    retries=2,
    retry_delay_seconds=10,
    cache_policy=NO_CACHE,
)
def pull_project():
    project_dir = Path(__file__).resolve().parent

    subprocess.run(  # nosec B603
        ["/usr/bin/git", "pull", "--ff-only", "origin", "main"],
        cwd=project_dir,
        check=True,
        shell=False,
    )

    print("Project successfully synchronized with GitHub.")


# ==========================
# TASKS: CODE
# ==========================


@task(name="Install dependencies")
def install_dependencies():
    subprocess.run(  # nosec B603
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True,
        shell=False,
    )


@task(name="Format code")
def format_code():
    subprocess.run(  # nosec B603
        [sys.executable, "-m", "black", *CODE_FILES],
        check=True,
        shell=False,
    )


@task(name="Check code quality")
def check_code_quality():
    subprocess.run(  # nosec B603
        [sys.executable, "-m", "flake8", *CODE_FILES],
        check=True,
        shell=False,
    )


@task(name="Security analysis", cache_policy=NO_CACHE)
def security_analysis():
    production_files = [file for file in CODE_FILES if file != "test_model_pipeline.py"]

    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "bandit",
            *production_files,
        ],
        check=True,
        shell=False,
    )

    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "bandit",
            "-s",
            "B101",
            "test_model_pipeline.py",
        ],
        check=True,
        shell=False,
    )


@task(name="Unit tests")
def unit_tests():
    subprocess.run(  # nosec B603
        [sys.executable, "-m", "pytest", "test_model_pipeline.py", "-v"],
        check=True,
        shell=False,
    )


# ==========================
# TASKS: MACHINE LEARNING
# ==========================


@task(name="Prepare data", cache_policy=NO_CACHE)
def prepare_data_task():
    return prepare_data()


@task(name="Train model")
def train_model_task(x_train, y_train):
    return train_model(x_train, y_train)


@task(name="Save model", cache_policy=NO_CACHE)
def save_model_task(model):
    save_model(model)


@task(name="Load model", cache_policy=NO_CACHE)
def load_model_task():
    return load_model()


@task(name="Evaluate model")
def evaluate_model_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


@task(name="Predict", cache_policy=NO_CACHE)
def predict_task(features):
    predictions = predict(features)

    results = pd.DataFrame({"Prediction": predictions})

    results.to_csv("predictions.csv", index=False)

    print("Predictions saved to predictions.csv")

    return predictions


@flow(name="install", log_prints=True)
def install_flow():
    pull_project()
    install_dependencies()


@flow(name="clean", log_prints=True)
def clean_flow():
    clean_task()


@task(name="Clean project", cache_policy=NO_CACHE)
def clean_task():
    project_dir = Path(__file__).resolve().parent

    deleted = 0

    cache_dir = project_dir / "__pycache__"

    if cache_dir.is_dir():
        for file in cache_dir.glob("*.pyc"):
            if file.is_file():
                file.unlink()
                deleted += 1

    print(f"Temporary files removed: {deleted}")

    return deleted


# ==========================
# FLOWS
# ==========================


@flow(name="code", log_prints=True)
def code_flow(sync=True):
    if sync:
        pull_project()

    install_dependencies()
    format_code()
    check_code_quality()
    security_analysis()
    unit_tests()


@flow(name="all", log_prints=True)
def all_flow():
    pull_project()

    code_flow(sync=False)

    x_train, x_test, y_train, y_test = prepare_data_task()

    model = train_model_task(x_train, y_train)

    save_model_task(model)

    accuracy = evaluate_model_task(model, x_test, y_test)

    return accuracy


@flow(name="train", log_prints=True)
def train_flow():
    pull_project()

    x_train, _, y_train, _ = prepare_data_task()

    model = train_model_task(x_train, y_train)

    save_model_task(model)

    return model


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    _, x_test, _, y_test = prepare_data_task()

    model = load_model_task()

    accuracy = evaluate_model_task(model, x_test, y_test)

    return accuracy


@flow(name="predict", log_prints=True)
def predict_flow():
    _, x_test, _, _ = prepare_data_task()

    predictions = predict_task(x_test)

    print(f"Total predictions: {len(predictions)}")

    return predictions


# ==========================
# COMMAND LINE INTERFACE
# =========================


def main():
    parser = argparse.ArgumentParser(description="MLOps pipeline with Prefect")

    parser.add_argument(
        "--flow",
        choices=[
            "all",
            "train",
            "entrainement",
            "evaluate",
            "code",
            "predict",
            "install",
            "clean",
        ],
        required=True,
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()
    elif args.flow in ["train", "entrainement"]:
        train_flow()
    elif args.flow == "evaluate":
        evaluate_flow()
    elif args.flow == "code":
        code_flow()
    elif args.flow == "predict":
        predict_flow()
    elif args.flow == "install":
        install_flow()
    elif args.flow == "clean":
        clean_flow()


if __name__ == "__main__":
    main()
