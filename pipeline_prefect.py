import argparse
import subprocess  # nosec B404
import sys
from pathlib import Path

import pandas as pd
from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from model_pipeline import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model,
    predict,
)

# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent

CODE_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "deploiement_prefect.py",
    "webhook_api.py",
    "app.py",
    "streamlit_app.py",
]


# ==========================================
# TASK 01 : GITHUB
# ==========================================


@task(
    name="Pull project from GitHub",
    retries=2,
    retry_delay_seconds=10,
    cache_policy=NO_CACHE,
)
def pull_project():
    subprocess.run(  # nosec B603
        ["/usr/bin/git", "pull", "--ff-only", "origin", "main"],
        cwd=PROJECT_DIR,
        check=True,
        shell=False,
    )
    print("Project synchronized with GitHub.")


# ==========================================
# TASK 02 : INSTALL DEPENDENCIES
# ==========================================


@task(name="Install dependencies", cache_policy=NO_CACHE)
def install_dependencies():
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements.txt",
        ],
        cwd=PROJECT_DIR,
        check=True,
        shell=False,
    )


# ==========================================
# TASK 03 : BLACK
# ==========================================


@task(name="Format code", cache_policy=NO_CACHE)
def format_code():
    subprocess.run(  # nosec B603
        [sys.executable, "-m", "black", *CODE_FILES],
        cwd=PROJECT_DIR,
        check=True,
        shell=False,
    )


# ==========================================
# TASK 04 : FLAKE8
# ==========================================


@task(name="Check code quality", cache_policy=NO_CACHE)
def check_code_quality():
    subprocess.run(  # nosec B603
        [sys.executable, "-m", "flake8", *CODE_FILES],
        cwd=PROJECT_DIR,
        check=True,
        shell=False,
    )


# ==========================================
# TASK 05 : BANDIT
# ==========================================


@task(name="Security analysis", cache_policy=NO_CACHE)
def security_analysis():
    subprocess.run(  # nosec B603
        [sys.executable, "-m", "bandit", *CODE_FILES],
        cwd=PROJECT_DIR,
        check=True,
        shell=False,
    )


# ==========================================
# TASK 06 : PYTEST
# ==========================================


@task(name="Unit tests", cache_policy=NO_CACHE)
def unit_tests():
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "pytest",
            "test_model_pipeline.py",
            "tests/test_api.py",
            "-v",
        ],
        cwd=PROJECT_DIR,
        check=True,
        shell=False,
    )


# ==========================================
# TASK 07 : PREPARE DATA
# ==========================================


@task(name="Prepare data", cache_policy=NO_CACHE)
def prepare_data_task():
    return prepare_data()


# ==========================================
# TASK 08 : TRAIN MODEL
# ==========================================


@task(name="Train model", cache_policy=NO_CACHE)
def train_model_task(x_train, y_train):
    return train_model(x_train, y_train)


# ==========================================
# TASK 09 : SAVE MODEL
# ==========================================


@task(name="Save model", cache_policy=NO_CACHE)
def save_model_task(model):
    save_model(model)


# ==========================================
# TASK 10 : LOAD MODEL
# ==========================================


@task(name="Load model", cache_policy=NO_CACHE)
def load_model_task():
    return load_model()


# ==========================================
# TASK 11 : EVALUATE MODEL
# ==========================================


@task(name="Evaluate model", cache_policy=NO_CACHE)
def evaluate_model_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


# ==========================================
# TASK 12 : PREDICT
# ==========================================


@task(name="Predict", cache_policy=NO_CACHE)
def predict_task(features):
    predictions = predict(features)

    results = pd.DataFrame({"Prediction": predictions})

    results.to_csv(
        PROJECT_DIR / "predictions.csv",
        index=False,
    )

    print("Predictions saved to predictions.csv")

    return predictions


# ==========================================
# TASK 13 : CLEAN PROJECT
# ==========================================


@task(name="Clean project", cache_policy=NO_CACHE)
def clean_task():
    deleted = 0
    cache_dir = PROJECT_DIR / "__pycache__"

    if cache_dir.is_dir():
        for file in cache_dir.glob("*.pyc"):
            if file.is_file():
                file.unlink()
                deleted += 1

    print(f"Temporary files removed: {deleted}")

    return deleted


# ==========================================
# TASK 14 : START FASTAPI
# ==========================================


@task(name="Start FastAPI server", cache_policy=NO_CACHE)
def start_api():
    print("Starting FastAPI on port 8001...")

    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8001",
        ],
        cwd=PROJECT_DIR,
        check=True,
        shell=False,
    )


# ==========================================
# TASK 15 : START STREAMLIT
# ==========================================


@task(name="Start Streamlit UI", cache_policy=NO_CACHE)
def start_ui():
    print("Starting Streamlit on port 8501...")

    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "streamlit_app.py",
            "--server.port",
            "8501",
            "--server.address",
            "127.0.0.1",
            "--server.headless",
            "true",
        ],
        cwd=PROJECT_DIR,
        check=True,
        shell=False,
    )


# ==========================================
# FLOW 01 : CODE
# ==========================================


@flow(name="code", log_prints=True)
def code_flow(sync=True):
    if sync:
        pull_project()

    install_dependencies()
    format_code()
    check_code_quality()
    security_analysis()
    unit_tests()

    print("Code verification completed.")


# ==========================================
# FLOW 02 : ALL
# ==========================================


@flow(name="all", log_prints=True)
def all_flow():
    pull_project()

    code_flow(sync=False)

    x_train, x_test, y_train, y_test = prepare_data_task()

    model = train_model_task(x_train, y_train)

    save_model_task(model)

    accuracy = evaluate_model_task(
        model,
        x_test,
        y_test,
    )

    print(f"Final accuracy: {accuracy}")

    return accuracy


# ==========================================
# FLOW 03 : TRAIN
# ==========================================


@flow(name="train", log_prints=True)
def train_flow():
    pull_project()

    x_train, _, y_train, _ = prepare_data_task()

    model = train_model_task(x_train, y_train)

    save_model_task(model)

    print("Model trained and saved successfully.")

    return model


# ==========================================
# FLOW 04 : EVALUATE
# ==========================================


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    _, x_test, _, y_test = prepare_data_task()

    model = load_model_task()

    accuracy = evaluate_model_task(
        model,
        x_test,
        y_test,
    )

    print(f"Model accuracy: {accuracy}")

    return accuracy


# ==========================================
# FLOW 05 : PREDICT
# ==========================================


@flow(name="predict", log_prints=True)
def predict_flow():
    _, x_test, _, _ = prepare_data_task()

    predictions = predict_task(x_test)

    print(f"Total predictions: {len(predictions)}")

    return predictions


# ==========================================
# FLOW 06 : INSTALL
# ==========================================


@flow(name="install", log_prints=True)
def install_flow():
    pull_project()
    install_dependencies()

    print("Dependencies installed successfully.")


# ==========================================
# FLOW 07 : CLEAN
# ==========================================


@flow(name="clean", log_prints=True)
def clean_flow():
    clean_task()

    print("Project cleaned successfully.")


# ==========================================
# FLOW 08 : API
# ==========================================


@flow(name="api", log_prints=True)
def api_flow():
    start_api()


# ==========================================
# FLOW 09 : UI
# ==========================================


@flow(name="ui", log_prints=True)
def ui_flow():
    start_ui()


# ==========================================
# MAIN
# ==========================================


def main():
    parser = argparse.ArgumentParser(
        description="MLOps pipeline with Prefect, FastAPI and Streamlit"
    )

    parser.add_argument(
        "--flow",
        choices=[
            "all",
            "train",
            "entrainement",
            "evaluate",
            "predict",
            "install",
            "clean",
            "code",
            "api",
            "ui",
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

    elif args.flow == "predict":
        predict_flow()

    elif args.flow == "install":
        install_flow()

    elif args.flow == "clean":
        clean_flow()

    elif args.flow == "code":
        code_flow()

    elif args.flow == "api":
        api_flow()

    elif args.flow == "ui":
        ui_flow()


if __name__ == "__main__":
    main()
