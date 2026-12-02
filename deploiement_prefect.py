from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import all_flow, train_flow

if __name__ == "__main__":

    all_deployment = all_flow.to_deployment(
        name="ml-pipeline-all",
        schedules=[
            Cron(
                "0 2 * * *",
                timezone="Africa/Tunis",
            )
        ],
    )

    train_deployment = train_flow.to_deployment(
        name="ml-pipeline-train",
        schedules=[
            Cron(
                "0 4 * * *",
                timezone="Africa/Tunis",
            )
        ],
    )

    serve(
        all_deployment,
        train_deployment,
        limit=1,
    )
