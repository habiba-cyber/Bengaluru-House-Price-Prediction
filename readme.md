# Bengaluru House Price Prediction

An end-to-end machine learning project that explores Bengaluru real estate data (`Bengaluru_House_Data.csv`), trains regression models using an object-oriented notebook workflow (`House.ipynb`), and serves interactive house price predictions via a Streamlit web app (`streamlit_app.py`).

## Features

- **Object-Oriented ML Pipeline (`House.ipynb`)**:
  - `Data` & `DataProcessor`: CSV ingestion, shape/null inspection, and summary statistics
  - `Graph`, `UnivariateAnalysis`, & `BivariateAnalysis`: Price, area type, BHK, availability, location, and square-footage visualizations with Matplotlib and Seaborn
  - `PricePredictionModel`: Cleans `total_sqft` values (ranges and unit strings), splits data (80/20), and trains **Linear Regression** or **Random Forest Regressor** models evaluated with MSE and $R^2$
  - `Pickle`: Serializes and reloads trained models (`random_forest_model.pkl`)
- **Interactive Streamlit Web App (`streamlit_app.py`)**:
  - Takes user inputs for `total_sqft`, `bhk`, and `bath`
  - Loads `random_forest_model.pkl` and outputs predicted house price in **Rs (Lakhs)**

## Model Performance

Evaluated in `House.ipynb` using `RandomForestRegressor` on features `['total_sqft', 'bhk', 'bath']`:

- **MSE:** `5358.58`
- **R² Score:** `0.54`

## Project Structure

```text
Bengaluru House Prediction/
├── Bengaluru_House_Data.csv
├── Bengaluru_House_Prediction.html
├── House.ipynb
├── random_forest_model.pkl
├── streamlit_app.py
├── readme.md
└── .gitignore
```

## Tech Stack

- **Python**, **Pandas**, **NumPy**
- **Scikit-learn** (`LinearRegression`, `RandomForestRegressor`)
- **Matplotlib**, **Seaborn**
- **Streamlit**

## Getting Started

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn streamlit
   ```

3. **Run the Streamlit app:**
   ```bash
   streamlit run streamlit_app.py
   ```
