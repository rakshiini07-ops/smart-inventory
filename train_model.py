import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("aqi.xlsx.csv")

# Remove useless column
df = df.drop(columns=["note"])

le_state = LabelEncoder()
le_area = LabelEncoder()
le_pollutant = LabelEncoder()
le_status = LabelEncoder()

df["state"] = le_state.fit_transform(df["state"])
df["area"] = le_area.fit_transform(df["area"])
df["prominent_pollutants"] = le_pollutant.fit_transform(df["prominent_pollutants"])
df["air_quality_status"] = le_status.fit_transform(df["air_quality_status"])

X = df[
    [
        "aqi_value",
        "state",
        "area",
        "number_of_monitoring_stations",
        "prominent_pollutants"
    ]
]

y = df["air_quality_status"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(n_estimators=100)

model.fit(X_train, y_train)

joblib.dump(model, "model.pkl")
joblib.dump(le_state, "state_encoder.pkl")
joblib.dump(le_area, "area_encoder.pkl")
joblib.dump(le_pollutant, "pollutant_encoder.pkl")
joblib.dump(le_status, "status_encoder.pkl")

print("Model saved successfully!")