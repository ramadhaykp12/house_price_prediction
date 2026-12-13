import streamlit as st
import pickle
import numpy as np

# Load the trained model
with open('linear_regression_model.pkl', 'rb') as file:
    model = pickle.load(file)

# load the scaler
with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

# Define the Streamlit app
st.title('House Price Prediction')
st.write('Enter the features of the house to predict its price.')

# Input the bedrooms
bedrooms = st.number_input('Number of Bedrooms', min_value=1, max_value=10, value=3)

# input the bathrooms
bathrooms = st.number_input('Number of Bathrooms', min_value=1, max_value=10, value=2)  

# input sqft living
sqft_living = st.number_input('Square Footage of Living Area', min_value=100, max_value=10000, value=1500)

# input sqft lot
sqft_lot = st.number_input('Square Footage of Lot', min_value=100, max_value=100000, value=5000)

# input floors
floors = st.number_input('Number of Floors', min_value=1, max_value=5, value=1) 

# input waterfront
waterfront = st.selectbox('Waterfront (0 = No, 1 = Yes)', options=[0, 1])   

# input view
view = st.selectbox('View (0 = None, 1 = Poor, 2 = Average, 3 = Good, 4 = Excellent)', options=[0, 1, 2, 3, 4]) 

# input condition
condition = st.selectbox('Condition (1 = Poor, 2 = Fair, 3 = Average, 4 = Good, 5 = Excellent)', options=[1, 2, 3, 4, 5])   

# input sqft basement
sqft_basement = st.number_input('Square Footage of Basement', min_value=0, max_value=5000, value=0) 

# input year built
year_built = st.number_input('Year Built', min_value=1800, max_value=2024, value=2000)      

# input year renovated
year_renovated = st.number_input('Year Renovated (0 if never renovated)',  min_value=0, max_value=2024, value=0)    

# Predict button
if st.button('Predict Price'):
    # Create a feature array
    features = np.array([[bedrooms, bathrooms, sqft_living, sqft_lot, floors, waterfront, view, condition, sqft_basement, year_built, year_renovated]])
    
    # Scale the features
    scaled_features = scaler.transform(features)
    
    # Make prediction
    predicted_price = model.predict(scaled_features)
    
    # Display the predicted price
    st.success(f'The predicted price of the house is: ${predicted_price[0]:,.2f}')