from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import pandas as pd
import os

app = Flask(__name__)
CORS(app)

model = None
label_encoder = None

def load_model():
    global model, label_encoder
    try:
        model = joblib.load('air_quality_model.pkl')
        label_encoder = joblib.load('label_encoder.pkl')
        print("Model and label encoder loaded successfully.")
    except FileNotFoundError:
        print("Model files not found. Please train the model first.")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/aqc')
def aqc():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or label_encoder is None:
        return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500
    
    try:
        data = request.json

        features = [
            float(data.get('temperature', 0)) if data.get('temperature') != '' else 0,
            float(data.get('humidity', 0)) if data.get('humidity') != '' else 0,
            float(data.get('pm25', 0)) if data.get('pm25') != '' else 0,
            float(data.get('pm10', 0)) if data.get('pm10') != '' else 0,
            float(data.get('no2', 0)) if data.get('no2') != '' else 0,
            float(data.get('so2', 0)) if data.get('so2') != '' else 0,
            float(data.get('co', 0)) if data.get('co') != '' else 0,
            float(data.get('proximity', 0)) if data.get('proximity') != '' else 0,
            float(data.get('population', 0)) if data.get('population') != '' else 0
        ]
        
        feature_names = ['Temperature', 'Humidity', 'PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'Proximity_to_Industrial_Areas', 'Population_Density']
        df = pd.DataFrame([features], columns=feature_names)
        
        prediction_encoded = model.predict(df)[0]
        prediction = label_encoder.inverse_transform([prediction_encoded])[0]
        
        return jsonify({'prediction': prediction})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    load_model()
    app.run(host='0.0.0.0', port=1111, debug=False)
