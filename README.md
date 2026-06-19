# Air Quality Index Prediction System

## Overview

This project is an AI-powered Air Quality Index (AQI) Prediction System built using Machine Learning and Streamlit. The application predicts air quality status based on pollutant levels and environmental parameters.

## Features

* Predicts Air Quality Status
* Interactive Streamlit Dashboard
* Machine Learning Model Integration
* Data Visualization
* User-Friendly Interface
* Real-time Prediction Results

## Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* Streamlit
* Pickle

## Project Structure

```
air-quality-app/
│
├── app.py
├── aqi.xlsx.csv
├── model.pkl
├── area_encoder.pkl
├── pollutant_encoder.pkl
├── state_encoder.pkl
├── assets/
│   ├── bg1.jpg
│   └── style.css
└── requirements.txt
```

## Installation

1. Clone the repository

```bash
git clone https://github.com/rakshiini07-ops/smart-inventory.git
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Run the application

```bash
streamlit run app.py
```

## Machine Learning Workflow

1. Data Collection
2. Data Preprocessing
3. Feature Encoding
4. Model Training
5. Model Evaluation
6. Deployment with Streamlit

## Sample Prediction Output

* Good
* Satisfactory
* Moderate
* Poor
* Very Poor
* Severe

## Future Enhancements

* Live AQI API Integration
* Weather Data Integration
* AQI Forecasting
* Interactive Maps
* Mobile-Friendly Dashboard

## Author

Rakshiini Venkatarajan
