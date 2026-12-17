# Car Price Predictor

**Try it online:** https://car-price-predictor-xpcphrfye38ktxeqcgao3w.streamlit.app ([العربية](https://car-price-predictor-xpcphrfye38ktxeqcgao3w.streamlit.app/?lang=ar))

Estimates the auction price of a used car, gives the range it usually falls in, and shows what similar cars really sold for.

![Pricing a car](screenshots/price-a-car.png)

## Results

Measured on 52,698 cars the models never saw.

| Model | Trained on | Average miss | Typical miss | Within 10% of the real price | R² |
|---|---|---|---|---|---|
| **Gradient boosting** | 421,581 | $1,131 | 6.7% | 65% | 0.955 |
| Random forest | 48,000 | $1,708 | 9.3% | 52% | 0.896 |
| KNN | 48,000 | $1,583 | 8.7% | 55% | 0.908 |
| Linear regression | 48,000 | $2,423 | 12.3% | 43% | 0.817 |
| Median price | 421,581 | $6,922 | 39.5% | 14% | -0.024 |

The price range in the dashboard held the real price for 80% of the test cars.

![Model results](screenshots/models.png)

## How it works

- Gradient boosting (LightGBM) learns the log of the price, so a 10% miss counts the same on a cheap and an expensive car.
- Inputs are age, mileage, condition, make, model, trim, body and gearbox.
- The range comes from a separate 10% of cars: how far off the model was for cars in the same price band.

## Cleaning that mattered

- **Condition grades.** The file stores a grade of 2.8 as 28 but a grade of 3.0 as 3, so the best grade, 5, looked like one of the worst. `pricing.py` puts them on one scale.
- **Repeat sales.** Only one sale per car (VIN) is kept, so the same car cannot be in both training and test.
- **MMR left out.** The auction's own estimate would give the model the answer.

## Why the target changed

The first version predicted `remaining_years` and scored R² = 0.9988. That column came from a formula over age, mileage and condition, and the models received the same columns, so the score only showed they could copy the formula. `sellingprice` is a recorded value. The first version is in `original_version/`.

## Data

[Vehicle Sales Data on Kaggle](https://www.kaggle.com/datasets/syedanwarafridi/vehicle-sales-data), 558,837 US auction sales. The file is 88 MB, so it is not in this repository. The dashboard runs without it.

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

To train again, put `car_prices.csv` in this folder and run `python train.py`.

## Files

- `app.py`: the dashboard
- `pricing.py`: cleaning rules and inputs
- `train.py`: trains, compares and saves the model
- `car_price_model.ipynb`: the full analysis
- `price_model.joblib`, `metrics.json`, `catalog.json`, `sales.csv.gz`, `test_predictions.csv`: made by `train.py`

## Limits

US sales, mostly from 2014 and 2015, with no accident or service history. Do not use it to set a price in Egypt. Pontiac is the weakest make, with a typical miss of about 18%.

University team project, Machine Learning, Delta University.
