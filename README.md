# House Price Prediction

A machine learning project that predicts house prices based on property area, number of bedrooms, and location. The project trains a Random Forest regressor on real estate data, saves the model, and exposes a Flask API for online prediction.

## Overview

This project includes:

- Data preprocessing and feature engineering
- Model training using a Random Forest regressor
- Model persistence with pickle
- A Flask API to predict prices from JSON input
- A simple Python prediction helper for local testing

The current training workflow uses the Delhi dataset from `data/Delhi.csv`.

## Project Structure

```text
housePricePrediction/
├── app.py                  # Flask API entry point
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── data/
│   ├── Bangalore.csv
│   └── Delhi.csv
├── model/
│   ├── house_model.pkl     # Trained model
│   └── columns.pkl         # Model input columns
├── notebooks/
│   └── actual_vs_predicted.png
├── src/
│   ├── predict.py          # Prediction helper script
│   └── train.py            # Model training script
└── .gitignore
```

## Tech Stack

- Python 3
- pandas
- numpy
- scikit-learn
- matplotlib
- Flask

## Setup

1. Open a terminal in the project root.
2. Create and activate a virtual environment:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the Model

Run:

```bash
python src/train.py
```

This script:

- loads the Delhi dataset
- removes extreme outliers
- groups rare locations into `Other`
- converts location into one-hot encoded columns
- trains a Random Forest regressor
- saves the trained model and feature columns in the `model/` folder
- generates an actual-vs-predicted plot in `notebooks/`

After training, the model files will be created as:

- `model/house_model.pkl`
- `model/columns.pkl`

## Run the API

Start the Flask application:

```bash
python app.py
```

The API runs on the default Flask port:

- `http://127.0.0.1:5000`

### Prediction endpoint

- `POST /predict`

Example request body:

```json
{
  "area": 1200,
  "bedrooms": 2,
  "location": "Dwarka"
}
```

Example response:

```json
{
  "location": "Dwarka",
  "area": 1200,
  "bedrooms": 2,
  "predicted_price": 6250000
}
```

### Test with curl

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"area": 1200, "bedrooms": 2, "location": "Dwarka"}'
```

## Local Prediction Helper

You can also use the prediction helper in `src/predict.py` for quick testing:

```bash
python src/predict.py
```

This script loads the saved model and demonstrates example predictions for sample areas and locations.

## Notes

- The training script currently reads only `data/Delhi.csv`.
- The model expects categorical location values that match the encoded training columns.
- For unknown locations, it falls back to `Location_Other` if present.
- The prediction target is trained on log-transformed prices, and the model converts back to actual price values during prediction.

## Future Improvements

Possible next steps for the project:

- add support for more cities and a city selector
- improve preprocessing for additional property features
- deploy the API to a web server or cloud service
- expose a front-end interface for users
- add automated evaluation and model comparison

## License

This project is for educational and demonstration purposes.
