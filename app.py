# -*- coding: utf-8 -*-
"""
Created on  16 october, 2025

@author: ETTB-Btech
"""
# -*- coding: utf-8 -*-
"""
Alain Bonheur RUGWIRO SHEMA  
"""

import numpy as np
import pickle
import pandas as pd
import streamlit as st

# Load trained model
loaded_model = pickle.load(open('car_sales_data.pkl', 'rb'))

# ---- Label mappings (from your model) ----
manufacturer_map = {'BMW': 0, 'Ford': 1, 'Porsche': 2, 'Toyota': 3, 'VW': 4}
model_map = {
    '718 Cayman': 0, '911': 1, 'Cayenne': 2, 'Fiesta': 3, 'Focus': 4,
    'Golf': 5, 'M5': 6, 'Mondeo': 7, 'Passat': 8, 'Polo': 9,
    'Prius': 10, 'RAV4': 11, 'X3': 12, 'Yaris': 13, 'Z4': 14
}
fuel_type_map = {'Diesel': 0, 'Hybrid': 1, 'Petrol': 2}

# ---- Prediction function ----
def car_price_prediction(Manufacturer, Model, Fuel_type, engine_size, year_of_manufacture, mileage):
    new_car = pd.DataFrame([{
        "Manufacturer": Manufacturer,
        "Model": Model,
        "Fuel type": Fuel_type,
        "Engine size": engine_size,
        "Year of manufacture": year_of_manufacture,
        "Mileage": mileage
    }])
    predicted_price = loaded_model.predict(new_car)
    return predicted_price[0]

# ---- Streamlit App ----
def main():
    st.title('🚗 shema system of car price prediction')

    # --- Dropdowns for words ---
    manufacturer = st.selectbox('Select Manufacturer:', list(manufacturer_map.keys()))
    model = st.selectbox('Select Model:', list(model_map.keys()))
    fuel_type = st.selectbox('Select Fuel Type:', list(fuel_type_map.keys()))

    # --- Numeric inputs ---
    engine_size = st.number_input('Enter Engine Size (e.g., 1.8)', min_value=0.0, step=0.1)
    year_of_manufacture = st.number_input('Enter Year of Manufacture (e.g., 2020)', min_value=1900, max_value=2100, step=1)
    mileage = st.number_input('Enter Mileage (e.g., 50000)', min_value=0.0, step=100.0)

    # --- Prediction Button ---
    if st.button('Predict Price'):
        # Convert text selections to numeric using mappings
        Manufacturer_encoded = manufacturer_map[manufacturer]
        Model_encoded = model_map[model]
        Fuel_type_encoded = fuel_type_map[fuel_type]

        # Predict price
        price = car_price_prediction(
            Manufacturer_encoded, Model_encoded, Fuel_type_encoded,
            engine_size, year_of_manufacture, mileage
        )
        st.success(f'💰 The predicted car price is: ${price:.2f}')

if __name__ == '__main__':
    main()
