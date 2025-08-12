# House Price Prediction Model

This project implements a linear regression model to predict housing prices based on various features. It's a complete machine learning pipeline demonstrating data preprocessing, model training, and evaluation.

## Technologies
* Python
* Pandas
* Scikit-learn

## How to Run

This script requires two data files to run correctly:

1.  **`Housing.csv`**: The main training dataset. This must be downloaded from Kaggle.
    * [**Download the dataset here**](https://www.kaggle.com/datasets/harishkumardatalab/housing-price-prediction)
2.  **`new_samples.csv`**: A small file with a few test samples for prediction. This file is **included in this repository** for demonstration purposes.

Please place both `Housing.csv` and `new_samples.csv` in the same directory as the Python script.

## Features
* **Data Cleaning:** A robust preprocessing function handles categorical data and normalizes numeric features.
* **Model Training:** A `LinearRegression` model is trained on the prepared data.
* **Performance Evaluation:** The model's accuracy is measured using R-squared and Root Mean Squared Error (RMSE).

## Sample Output
![Sample Predictions](Final_Output_SS.png)
