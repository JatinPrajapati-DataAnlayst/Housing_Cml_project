import streamlit as st
import pandas as pd     
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from catboost import CatBoostRegressor



st.title("California Housing Price Prediction - Machine Learning Model Deployment")

Best_model = pickle.load(open('housing.pkl', 'rb'))


# Get The input data from the user which i need to be predict the price of the house

st.sidebar.header("User Input Parameters")

MedInc = st.sidebar.slider("Median Income", 20000, 150000, 20000)
HouseAge = st.sidebar.slider("House Age", 1, 100, 25)
AveRooms = st.sidebar.slider("Average Rooms", 1, 10, 5)
AveBedrms = st.sidebar.slider("Average Bedrooms", 1, 10, 5)
Population = st.sidebar.slider("Population", 100, 50000, 1000)
AveOccup = st.sidebar.slider("Average Occupancy", 1, 10, 5)
Latitude = st.sidebar.slider("Latitude", 32.0, 42.0, 37.0)
Longitude = st.sidebar.slider("Longitude", -124.0, -114.0, -120.0)

# convert the input data into a dataframe
input_data = pd.DataFrame({
    "MedInc": [MedInc],
    "HouseAge": [HouseAge],
    "AveRooms": [AveRooms],
    "AveBedrms": [AveBedrms],
    "Population": [Population],
    "AveOccup": [AveOccup],
    "Latitude": [Latitude],
    "Longitude": [Longitude]
})


# Make the prediction using the loaded model
prediction = Best_model.predict(input_data)

if st.button("Prediction"):
   st.write(f"The predicted price of the house is: ${prediction[0]:,.2f}")
else:
   st.write("Please adjust the parameters and click the 'Prediction' button to see the predicted house price.")
   
