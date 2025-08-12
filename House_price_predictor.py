# question_1_house_price_predictor.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

def preprocess_data(df, scaler=None, fit_scaler=False):
    """
    Prepares raw housing data for modeling.
    Handles categorical feature encoding and scales numeric features.
    """
    df_processed = df.copy()

    # Convert binary features ('yes'/'no') to numeric (1/0)
    binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
    for col in binary_cols:
        if col in df_processed.columns:
            df_processed[col] = df_processed[col].map({'yes': 1, 'no': 0})

    # One-hot encode the furnishing status, dropping one column to avoid multicollinearity
    if 'furnishingstatus' in df_processed.columns:
        status_dummies = pd.get_dummies(df_processed['furnishingstatus'], prefix='furnish', drop_first=True, dtype=int)
        df_processed = pd.concat([df_processed, status_dummies], axis=1)
        df_processed.drop('furnishingstatus', axis=1, inplace=True)

    # Scale numeric features to a standard range
    numeric_features = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking']
    
    # Fit the scaler only on training data to prevent data leakage
    if fit_scaler:
        scaler = StandardScaler()
        df_processed[numeric_features] = scaler.fit_transform(df_processed[numeric_features])
    elif scaler:
        # Apply the already-fitted scaler to test data
        features_to_scale = [f for f in numeric_features if f in df_processed.columns]
        df_processed[features_to_scale] = scaler.transform(df_processed[features_to_scale])

    return df_processed, scaler

# --- Main Execution ---
try:
    housing_df = pd.read_csv('Housing.csv')
    new_samples_df = pd.read_csv('new_samples.csv')
except FileNotFoundError as e:
    print(f"Error: Could not find '{e.filename}'. Ensure it's in the same directory.")
    exit()

# Create the training set and the scaler object
processed_housing_df, scaler_object = preprocess_data(housing_df, fit_scaler=True)
y = processed_housing_df.pop('price')
X = processed_housing_df

# Prepare the final test samples using the same scaler
processed_new_samples_df, _ = preprocess_data(new_samples_df, scaler=scaler_object)

# Align columns to ensure test data matches the model's expected input format
X, processed_new_samples_df = X.align(processed_new_samples_df, join='left', axis=1, fill_value=0)

# Split data for training and internal validation
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the regression model
model = LinearRegression()
model.fit(X_train, y_train)

# --- Model Performance Evaluation ---
print("--- Model Evaluation ---")
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
print(f"R-squared (R2 Score): {r2:.2f}\n")

# --- Final Predictions ---
print("--- Predictions for New Samples ---")
final_predictions = model.predict(processed_new_samples_df)
results_df = new_samples_df.copy()
results_df['predicted_price'] = [f"${price:,.2f}" for price in final_predictions]
print(results_df)