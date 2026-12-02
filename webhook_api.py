import hashlib
import hmac
import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from prefect.client.orchestration import get_client

# Load private configuration
load_dotenv(Path(__file__).resolve().parent / ".env")

WEBHOOK_SECRET = os.getenv("GITHUB_WEBHOOK_SECRET")
GITHUB_REPOSITORY = os.getenv("GITHUB_REPOSITORY")
DEPLOYMENT_NAME = os.getenv(
    "PREFECT_DEPLOYMENT_NAME",
    "code/ml-pipeline-code",
)

if not WEBHOOK_SECRET or not GITHUB_REPOSITORY:
    raise RuntimeError("Missing webhook configuration")

logger = logging.getLogger(__name__)

app = FastAPI(
    title="MLOps GitHub Webhook",
    version="1.0.0",
)


# Verify GitHub HMAC SHA256 signature
def verify_signature(payload, signature):
    if not signature:
        return False

    expected_signature = (
        "sha256="
        + hmac.new(
            WEBHOOK_SECRET.encode("utf-8"),
            payload,
            hashlib.sha256,
        ).hexdigest()
    )

    return hmac.compare_digest(
        expected_signature,
        signature,
    )


# Health check endpoint
@app.get("/health")
async def health():
    return {"status": "ok"}


# GitHub webhook endpoint
@app.post("/webhook")
async def github_webhook(request: Request):

    payload = await request.body()

    signature = request.headers.get("X-Hub-Signature-256")

    if not verify_signature(payload, signature):
        raise HTTPException(
            status_code=403,
            detail="Invalid GitHub signature",
        )

    event = request.headers.get("X-GitHub-Event")

    if event == "ping":
        return {"status": "pong"}

    if event != "push":
        return {
            "status": "ignored",
            "reason": "Not a push event",
        }

    try:
        data = json.loads(payload)
    except (ValueError, UnicodeError):
        raise HTTPException(
            status_code=400,
            detail="Invalid JSON payload",
        )

    if not isinstance(data, dict):
        raise HTTPException(
            status_code=400,
            detail="Invalid payload",
        )

    repository_data = data.get("repository")

    if not isinstance(repository_data, dict):
        raise HTTPException(
            status_code=400,
            detail="Missing repository",
        )

    repository = repository_data.get("full_name")
    branch = data.get("ref")

    if repository != GITHUB_REPOSITORY:
        raise HTTPException(
            status_code=403,
            detail="Unauthorized repository",
        )

    if branch != "refs/heads/main" or data.get("deleted"):
        return {
            "status": "ignored",
            "reason": "Not a main branch update",
        }

    # Trigger Prefect deployment
    try:
        async with get_client() as client:

            deployment = await client.read_deployment_by_name(DEPLOYMENT_NAME)

            delivery = request.headers.get("X-GitHub-Delivery")

            flow_run = await client.create_flow_run_from_deployment(
                deployment_id=deployment.id,
                idempotency_key=(f"github-{delivery}" if delivery else None),
            )

    except Exception:
        logger.exception("Prefect deployment trigger failed")
        raise HTTPException(
            status_code=503,
            detail="Unable to trigger Prefect deployment",
        )

    return {
        "status": "triggered",
        "repository": repository,
        "branch": branch,
        "deployment": DEPLOYMENT_NAME,
        "flow_run_id": str(flow_run.id),
    }
