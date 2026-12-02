from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

VALID_CUSTOMER = {
    "CreditScore": 650,
    "Gender": "Male",
    "Age": 35,
    "Tenure": 5,
    "Balance": 50000,
    "NumOfProducts": 2,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 75000,
}


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_predict_valid_customer():
    response = client.post(
        "/predict",
        json=VALID_CUSTOMER,
    )

    assert response.status_code == 200
    assert response.json()["prediction"] in [0, 1]


def test_predict_missing_feature():
    data = VALID_CUSTOMER.copy()
    del data["Age"]

    response = client.post("/predict", json=data)

    assert response.status_code == 422


def test_predict_invalid_type():
    data = VALID_CUSTOMER.copy()
    data["Age"] = "abc"

    response = client.post("/predict", json=data)

    assert response.status_code == 422


def test_predict_negative_age():
    data = VALID_CUSTOMER.copy()
    data["Age"] = -5

    response = client.post("/predict", json=data)

    assert response.status_code == 422


def test_predict_invalid_gender():
    data = VALID_CUSTOMER.copy()
    data["Gender"] = "Unknown"

    response = client.post("/predict", json=data)

    assert response.status_code == 422


def test_predict_invalid_card():
    data = VALID_CUSTOMER.copy()
    data["HasCrCard"] = 2

    response = client.post("/predict", json=data)

    assert response.status_code == 422


def test_openapi():
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "/predict" in response.json()["paths"]
