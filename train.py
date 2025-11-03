import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
import joblib
import sys

def train_model(dataset_path):
    df = pd.read_csv(dataset_path)

    for col in ['Temperature', 'Humidity', 'PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'Proximity_to_Industrial_Areas', 'Population_Density']:
        if df[col].isnull().any():
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col].fillna(df[col].mean(), inplace=True)

    le = LabelEncoder()
    df['Air Quality Encoded'] = le.fit_transform(df['Air Quality'])

    X = df[['Temperature', 'Humidity', 'PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'Proximity_to_Industrial_Areas', 'Population_Density']]
    y = df['Air Quality Encoded']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    f1 = f1_score(y_test, y_pred, average='weighted')
    print(f"F1 Score: {f1}")

    joblib.dump(model, 'air_quality_model.pkl')
    joblib.dump(le, 'label_encoder.pkl')
    print("Model and Label Encoder saved successfully.")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python train.py <dataset_csv_path>")
        sys.exit(1)
    dataset_path = sys.argv[1]
    train_model(dataset_path)
