# Car Price Predictor

Estimates the auction price of a used car from its age, mileage, condition and model, with a Streamlit dashboard.

![Pricing a car](screenshots/price-a-car.png)

## Results

Trained on 48,000 cars and tested on 12,000 others.

| Model | Average error | Test R² | Cross-validated R² | Median error |
|---|---|---|---|---|
| Baseline (median) | $6,831 | -0.020 | -0.023 | 39.5% |
| Linear Regression (ridge) | $2,400 | 0.812 | 0.797 | 12.4% |
| **KNN Regressor** | $1,562 | 0.910 | 0.888 | 8.7% |
| Random Forest | $1,663 | 0.904 | 0.877 | 9.3% |

KNN was chosen on the cross-validated score. The baseline always answers with the median price.

## Why the project changed

The first version predicted `remaining_years` and scored R² = 0.9988. That column came from a formula over age, mileage and condition, and the models received the same columns, so the score only showed they could copy the formula. This version predicts `sellingprice`, a recorded value. The first version is in `original_version/`.

Two other fixes:

- **Condition grades.** The file stores a grade of 2.8 as 28 but a grade of 3.0 as 3, so the best grade, 5, looked like one of the worst. `pricing.py` puts them on one scale.
- **Repeat sales.** Only one sale per car (VIN) is kept, so the same car cannot be in both the training and the test part.

The auction's own estimate (`mmr`) is left out because it would give the model the answer.

## Data

[Vehicle Sales Data on Kaggle](https://www.kaggle.com/datasets/syedanwarafridi/vehicle-sales-data), 558,837 US auction sales. The file is 88 MB, so it is not in this repository. The dashboard runs without it.

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

To train again, download `car_prices.csv` from the link, put it in this folder and run `python train.py`.

## Files

- `pricing.py`: cleaning rules and preprocessing
- `train.py`: trains, compares and saves the best model
- `car_price_model.ipynb`: the full analysis
- `app.py`: the dashboard
- `price_model.joblib`, `metrics.json`, `sample_cars.csv`, `test_predictions.csv`: made by `train.py`

## Limits

US sales, mostly from 2014 and 2015, with no accident or service history. Do not use it to set a price in Egypt.

University team project, Machine Learning, Delta University.
