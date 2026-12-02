from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    train_flow,
    predict_flow,
    evaluate_flow,
    install_flow,
    clean_flow,
    code_flow,
)

if __name__ == "__main__":

    all_deployment = all_flow.to_deployment(
        name="ml-pipeline-all",
        schedules=[Cron("0 2 * * *", timezone="Africa/Tunis")],
    )

    train_deployment = train_flow.to_deployment(
        name="ml-pipeline-train",
        schedules=[Cron("0 3 * * 1", timezone="Africa/Tunis")],
    )

    predict_deployment = predict_flow.to_deployment(
        name="ml-pipeline-predict",
        schedules=[Cron("0 * * * *", timezone="Africa/Tunis")],
    )

    evaluate_deployment = evaluate_flow.to_deployment(
        name="ml-pipeline-evaluate",
        schedules=[],
    )

    install_deployment = install_flow.to_deployment(
        name="ml-pipeline-install",
        schedules=[],
    )

    clean_deployment = clean_flow.to_deployment(
        name="ml-pipeline-clean",
        schedules=[],
    )

    code_deployment = code_flow.to_deployment(
        name="ml-pipeline-code",
        schedules=[],
    )

    serve(
        all_deployment,
        train_deployment,
        predict_deployment,
        evaluate_deployment,
        install_deployment,
        clean_deployment,
        code_deployment,
        limit=1,
    )
