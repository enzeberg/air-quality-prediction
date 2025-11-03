# Air Quality Prediction System

A machine learning-powered web application that predicts air quality based on environmental and atmospheric parameters. Built with Flask and scikit-learn, this system uses a Random Forest classifier to categorize air quality levels.

## Features

- **Machine Learning Model**: Random Forest classifier trained on environmental data
- **REST API**: Flask-based API for air quality predictions
- **Web Interface**: User-friendly HTML interface for inputting parameters
- **Docker Support**: Containerized deployment with Docker and Docker Compose
- **Real-time Predictions**: Instant air quality classification based on input parameters

## Input Parameters

The model accepts the following environmental parameters:

- **Temperature**: Ambient temperature (°C)
- **Humidity**: Relative humidity (%)
- **PM2.5**: Particulate Matter 2.5 concentration (μg/m³)
- **PM10**: Particulate Matter 10 concentration (μg/m³)
- **NO2**: Nitrogen Dioxide concentration (ppb)
- **SO2**: Sulfur Dioxide concentration (ppb)
- **CO**: Carbon Monoxide concentration (ppm)
- **Proximity to Industrial Areas**: Distance metric
- **Population Density**: Population per unit area

## Project Structure

```
.
├── app.py                      # Flask application
├── train.py                    # Model training script
├── dataset.csv                 # Training dataset
├── air_quality_model.pkl       # Trained model (generated)
├── label_encoder.pkl           # Label encoder (generated)
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Docker configuration
├── docker/
│   └── docker-compose.yml      # Docker Compose configuration
└── templates/
    └── index.html              # Web interface
```

## Installation

### Prerequisites

- Python 3.11 or higher
- pip package manager
- Docker (optional, for containerized deployment)

### Local Setup

1. Clone the repository:

```bash
git clone <repository-url>
cd <project-directory>
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train the model:

```bash
python train.py dataset.csv
```

4. Run the application:

```bash
python app.py
```

The application will be available at `http://localhost:1111`

### Docker Setup

1. Build and run with Docker Compose:

```bash
cd docker
docker-compose up --build
```

2. Access the application at `http://localhost:1111`

## Usage

### Web Interface

1. Navigate to `http://localhost:1111` in your browser
2. Enter the environmental parameters in the form
3. Click "Predict" to get the air quality classification

### API Endpoint

**POST** `/predict`

Request body (JSON):

```json
{
  "temperature": 25.5,
  "humidity": 60,
  "pm25": 35.2,
  "pm10": 50.1,
  "no2": 40,
  "so2": 20,
  "co": 0.5,
  "proximity": 5,
  "population": 1000
}
```

Response:

```json
{
  "prediction": "Moderate"
}
```

### Training the Model

To retrain the model with new data:

```bash
python train.py <path-to-dataset.csv>
```

The script will:

- Load and preprocess the dataset
- Train a Random Forest classifier
- Evaluate the model using F1 score
- Save the trained model and label encoder

## Model Performance

The model is evaluated using the F1 score (weighted average) on the test set. The score is displayed during training.

## API Routes

- `GET /` - Web interface
- `GET /aqc` - Alternative route to web interface
- `POST /predict` - Air quality prediction endpoint

## Dependencies

- Flask 3.1.1 - Web framework
- Flask-CORS 6.0.1 - Cross-Origin Resource Sharing
- pandas 2.3.0 - Data manipulation
- scikit-learn 1.7.0 - Machine learning
- joblib 1.5.1 - Model serialization

## Development

### Running in Debug Mode

Edit `app.py` and change:

```python
app.run(host='0.0.0.0', port=1111, debug=True)
```

### Adding New Features

1. Update the feature list in both `train.py` and `app.py`
2. Retrain the model with the updated dataset
3. Test the predictions with the new features

## License

MIT
