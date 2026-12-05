# House Price Prediction (California Housing)

Regression project covering data loading, feature engineering, model comparison
(Ridge, Random Forest, Hist Gradient Boosting, XGBoost), evaluation
(RMSE, MAE, R², 5-fold CV), plots, and a Streamlit demo.

## Results

| Model | RMSE | R² |
|---|---|---|
| Hist Gradient Boosting (best) | 0.437 | 0.854 |
| XGBoost | 0.442 | 0.851 |
| Random Forest | 0.485 | 0.820 |
| Ridge Regression | 0.729 | 0.595 |

Target unit is $100,000, so the best model's typical error is about $44k.

![Model comparison](reports/model_comparison.png)
![Predicted vs actual](reports/predicted_vs_actual.png)
![Feature importance](reports/feature_importance.png)

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```
python -m src.train
streamlit run app.py
```

Outputs are saved to `reports/` and `models/`.

## Notes

- Data: California Housing (1990 census), downloaded automatically by scikit-learn.
- Treat results as a learning exercise, not a real valuation tool.