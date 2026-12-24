import datetime

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

BASE = ['precipitation', 'temp_max', 'temp_min', 'wind']
FEATURES = BASE + ['season_sin', 'season_cos']
LABELS = {'drizzle': 'Gerimis', 'rain': 'Hujan', 'sun': 'Cerah', 'snow': 'Bersalju', 'fog': 'Berkabut'}


def add_season(frame):
    # Day of year on a circle, so 31 December and 1 January stay close together.
    angle = 2 * np.pi * pd.to_datetime(frame['date']).dt.day_of_year / 365.25
    return frame.assign(season_sin=np.sin(angle), season_cos=np.cos(angle))


@st.cache_resource
def train():
    data = add_season(pd.read_csv('weather.csv'))
    X_train, X_test, y_train, y_test = train_test_split(data[FEATURES], data['weather'], test_size=0.3, random_state=42)
    # Rare weather gets more weight. min_samples_leaf was chosen by cross-validation on the training data.
    model = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight='balanced_subsample', random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, accuracy_score(y_test, y_pred), f1_score(y_test, y_pred, average='macro')


st.title('PENGOLAHAN DATA LAPORAN CUACA DI SEATTLE DENGAN RANDOM FOREST')
model, accuracy, f1 = train()
st.write(f'Akurasi data uji {accuracy:.1%} dan F1 rata-rata per kelas {f1:.2f}. Versi awal dengan KNN: 74.5% dan 0.37.')
st.write('Prediksi Data Baru')

date = st.date_input('Date', datetime.date(2015, 7, 1))
precipitation = st.number_input('Precipitation (mm)', min_value=0.0, value=0.0)
temp_max = st.number_input('Maximum Temperature (°C)', value=20.0)
temp_min = st.number_input('Minimum Temperature (°C)', value=12.0)
wind = st.number_input('Wind Velocity (m/s)', min_value=0.0, value=3.0)

if st.button('Predict'):
    if temp_min > temp_max:
        st.error('Suhu minimum tidak boleh lebih tinggi dari suhu maksimum.')
    else:
        row = add_season(pd.DataFrame([{'date': date, 'precipitation': precipitation, 'temp_max': temp_max, 'temp_min': temp_min, 'wind': wind}]))
        result = str(model.predict(row[FEATURES])[0])
        st.subheader(f'Prediction : {result}')
        st.write(f'Cuaca sedang {LABELS[result]}')
