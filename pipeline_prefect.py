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
)

CODE_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]


@task(name="Pull project from GitHub", retries=2, retry_delay_seconds=10)
def pull_project():
    project_dir = Path(__file__).resolve().parent

    subprocess.run(  # nosec B603
        ["git", "pull", "--ff-only", "origin", "main"],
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


@task(name="Security analysis")
def security_analysis():
    subprocess.run(  # nosec B603
        [sys.executable, "-m", "bandit", *CODE_FILES],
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


@task(name="Prepare data")
def prepare_data_task():
    return prepare_data()


@task(name="Train model")
def train_model_task(x_train, y_train):
    return train_model(x_train, y_train)


@task(name="Save model")
def save_model_task(model):
    save_model(model)


@task(name="Load model")
def load_model_task():
    return load_model()


@task(name="Evaluate model")
def evaluate_model_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


# ==========================
# FLOWS
# ==========================


@flow(name="code", log_prints=True)
def code_flow():
    install_dependencies()
    format_code()
    check_code_quality()
    security_analysis()
    unit_tests()


@flow(name="all", log_prints=True)
def all_flow():
    pull_project()

    code_flow()

    x_train, x_test, y_train, y_test = prepare_data_task()

    model = train_model_task(x_train, y_train)

    save_model_task(model)

    accuracy = evaluate_model_task(model, x_test, y_test)

    return accuracy


@flow(name="train", log_prints=True)
def train_flow():
    x_train, _, y_train, _ = prepare_data_task()

    model = train_model_task(x_train, y_train)

    return model


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    _, x_test, _, y_test = prepare_data_task()

    model = load_model_task()

    accuracy = evaluate_model_task(model, x_test, y_test)

    return accuracy


# ==========================
# COMMAND LINE INTERFACE
# ==========================


def main():
    parser = argparse.ArgumentParser(description="MLOps pipeline with Prefect")

    parser.add_argument(
        "--flow",
        choices=["all", "train", "entrainement", "evaluate", "code"],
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


if __name__ == "__main__":
    main()
