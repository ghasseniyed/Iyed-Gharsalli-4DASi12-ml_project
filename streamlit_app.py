import requests
import streamlit as st

API_URL = "http://127.0.0.1:8001"

st.set_page_config(
    page_title="Bank Customer Churn",
    page_icon="🏦",
    layout="wide",
)

# ==========================================
# API STATUS
# ==========================================

with st.sidebar:
    st.header("API Status")

    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=3,
        )

        if response.status_code == 200:
            health = response.json()

            if health.get("model_loaded"):
                st.success("API Online")
                st.write("Model loaded successfully")
                st.write(
                    "Model:",
                    health.get("model_type", "Unknown"),
                )
            else:
                st.warning("API Online - Model not loaded")
        else:
            st.error("API Error")

    except requests.exceptions.RequestException:
        st.error("API Offline")

    except (ValueError, AttributeError):
        st.error("Invalid API response")

    st.divider()
    st.write("API URL:", API_URL)
    st.button("Refresh Status")


st.title("🏦 Bank Customer Churn Prediction")

st.write(
    "Predict whether a customer will leave the bank "
    "using our Machine Learning model."
)

# ==========================================
# CUSTOMER FORM
# ==========================================

with st.form("customer_form"):
    st.subheader("Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        credit_score = st.number_input("Credit Score", 300, 850, 650)

        gender = st.selectbox("Gender", ["Male", "Female"])

        age = st.number_input("Age", 18, 100, 35)

    with col2:
        tenure = st.slider("Tenure (years)", 0, 10, 5)

        balance = st.number_input("Balance", 0.0, 1000000.0, 50000.0)

        num_products = st.selectbox("Number of Products", [1, 2, 3, 4], index=1)

    with col3:
        has_card = st.selectbox("Has Credit Card", ["Yes", "No"])

        active_member = st.selectbox("Active Member", ["Yes", "No"])

        salary = st.number_input("Estimated Salary", 0.0, 1000000.0, 75000.0)

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        type="primary",
    )

# ==========================================
# API PREDICTION
# ==========================================

if submitted:
    customer = {
        "CreditScore": credit_score,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": int(has_card == "Yes"),
        "IsActiveMember": int(active_member == "Yes"),
        "EstimatedSalary": salary,
    }

    with st.spinner("Prediction in progress..."):
        try:
            response = requests.post(
                f"{API_URL}/predict",
                json=customer,
                timeout=10,
            )

            if response.status_code == 200:
                result = response.json()
                prediction = result["prediction"]

                st.subheader("Prediction Result")

                st.metric("Prediction", prediction)

                if prediction == 0:
                    st.success("Customer will stay in the bank.")

                elif prediction == 1:
                    st.warning("Customer may leave the bank.")

                else:
                    st.error("Unexpected prediction.")

            elif response.status_code == 422:
                st.error("Invalid customer information.")

            elif response.status_code == 500:
                st.error("Internal API error.")

            else:
                st.error(f"API error: {response.status_code}")

        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to FastAPI. " "Please start the API server.")

        except requests.exceptions.Timeout:
            st.error("The API request timed out.")

        except requests.exceptions.RequestException:
            st.error("An error occurred during the API request.")

        except (ValueError, KeyError, TypeError):
            st.error("Invalid response received from the API.")
