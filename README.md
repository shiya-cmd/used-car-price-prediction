# Used Car Price Prediction

A complete beginner-friendly Python machine learning project. It cleans real CarDekho used-car listings, compares four regression models, saves the best model, and serves predictions through a Streamlit app.

## Project structure

```text
used-car-price-prediction/
├── app.py                         # Streamlit prediction and data exploration app
├── requirements.txt               # Python packages
├── data/
│   └── car_details.csv            # CarDekho listings dataset
├── src/
│   └── train.py                   # Cleaning, training, evaluation, and charts
├── models/                        # Created by training (saved pipeline and metrics)
└── reports/                       # Created by training (model comparison and plot)
```

## Setup and run

Python 3.10 or newer is suitable for the listed packages.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
streamlit run app.py
```

Training creates `models/car_price_model.joblib`, `models/metrics.json`, `reports/model_comparison.csv`, and `reports/training_results.png`. The dashboard reads those artifacts to show model performance and make predictions.

See [PROJECT_REPORT.md](PROJECT_REPORT.md) for the project write-up and the model comparison from the current training run.

## Dataset

The included `data/car_details.csv` is the CarDekho **Car details v3** dataset (8,128 rows), mirrored publicly at [chandanverma07/DataSets](https://github.com/chandanverma07/DataSets/blob/master/Car%20details%20v3.csv). It includes the listing name, year, selling price, kilometres driven, fuel, seller type, transmission, and ownership. Prices are in Indian rupees.

The repository copy is included so the project runs without a separate Kaggle download or account. The original dataset is commonly distributed via Kaggle as “Vehicle Dataset from CarDekho.”

## Method

- Extract brand and a two-word model family from the listing name; parse mileage, engine size, and power into numeric features.
- Keep rows with missing specifications so the pipeline can impute those values. Remove missing targets, impossible year/mileage values, and exact duplicates.
- Use median imputation and scaling for numeric Linear Regression inputs; impute and one-hot encode categorical fields.
- Compare Linear Regression, Random Forest, Extra Trees, and Gradient Boosting using shuffled 5-fold cross-validation on the training set. Select by average validation MAE, then report final scores on a separate 20% test set.
- See `models/metrics.json` and `reports/model_comparison.csv` for this run's metrics.

## Limitations

This is a semester-project demonstration. It predicts historical listing prices and cannot account for condition, city, service records, or current demand. Scores depend on this dataset and random split; the estimate is not a professional valuation.
