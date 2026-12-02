import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib


def prepare_data(data_path="Churn_Modelling.csv"):
    encoder = LabelEncoder()

    # Chargement des données
    data = pd.read_csv(data_path)

    # Suppression des colonnes inutiles
    data = data.drop(["Surname", "Geography"], axis=1)

    # Encodage de Gender
    data["Gender"] = encoder.fit_transform(data["Gender"])

    # Suppression des valeurs manquantes
    data = data.dropna()

    # Séparation des caractéristiques et de la cible
    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]

    # Division des données
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    # Standardisation des données
    scaler = StandardScaler()

    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # Sauvegarde du scaler
    joblib.dump(scaler, "scaler.joblib")

    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train):
    # Création du modèle Random Forest
    model = RandomForestClassifier(n_estimators=100, random_state=1)

    # Entraînement du modèle
    model.fit(x_train, y_train)

    # Retourner le modèle entraîné
    return model


def evaluate_model(model, x_test, y_test):
    # Prédiction sur les données de test
    y_pred = model.predict(x_test)

    # Calcul de l'accuracy
    accuracy = accuracy_score(y_test, y_pred)

    # Affichage du résultat
    print(f"Accuracy: {accuracy}")

    return accuracy


def predict(features):
    # Chargement du modèle sauvegardé
    model = joblib.load("model.joblib")

    # Prédiction
    prediction = model.predict(features)

    # Retourner le résultat
    return prediction


def save_model(model, model_path="model.joblib"):
    # Sauvegarde du modèle entraîné
    joblib.dump(model, model_path)

    # Confirmation de la sauvegarde
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    # Chargement du modèle sauvegardé
    model = joblib.load(model_path)

    # Confirmation du chargement
    print(f"Model loaded from {model_path}")

    # Retourner le modèle
    return model
