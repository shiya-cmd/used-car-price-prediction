# Used Car Price Prediction — Project Report

## 1. Abstract

This project uses supervised machine learning to estimate the selling price of a used car in India. The program learns from historical CarDekho listings, compares four regression algorithms, saves the model with the lowest error, and provides a simple Streamlit interface for trying predictions.

## 2. Problem statement

Used-car prices depend on several factors, including the vehicle's age, distance travelled, fuel type, transmission, seller type, and ownership history. The goal is to use those listing details to estimate the listed selling price.

## 3. Dataset

The project uses the CarDekho “Car details v3” CSV, containing 8,128 listings. It includes `name`, `year`, `selling_price`, `km_driven`, `fuel`, `seller_type`, `transmission`, and `owner`, along with mileage, engine size, power, and seat count. The target is `selling_price` in Indian rupees. After removing implausible year/mileage values and exact duplicates, 6,923 rows were used. Missing vehicle specifications are retained and imputed by the model pipeline.

## 4. Data preparation

1. Standardized column names and converted year, price, and distance to numeric values.
2. Filled missing names with “Unknown,” extracted the first word as brand, and the first two words as a model-family feature.
3. Parsed mileage, engine CC, and power in bhp from their text values. Missing specification values are kept for imputation; impossible year/mileage values are removed.
4. Removed exact duplicate rows and split the data into 80% training and 20% test sets (`random_state=42`).
5. Used 5-fold cross-validation on the training portion to compare candidate models by mean MAE. The separate test set is used once for the final metrics.
6. Numeric values are median-imputed; categories are most-frequent-imputed and one-hot encoded. Linear Regression also scales numeric values. Preprocessing is saved with each fitted pipeline.

## 5. Algorithms

- **Linear Regression:** simple baseline that fits a linear relationship between encoded features and price.
- **Random Forest Regressor:** averages many decision trees trained on different samples and feature subsets.
- **Extra Trees Regressor:** averages randomized decision trees; this was the best model on the held-out test set in this run.
- **Gradient Boosting Regressor:** builds shallow trees in sequence, with each tree correcting some earlier errors.

## 6. Evaluation

| Model | 5-fold CV MAE (₹) | Test MAE (₹) | Test RMSE (₹) | Test R² |
|---|---:|---:|---:|---:|
| Extra Trees | 79,062 | 79,044 | 167,849 | 0.912 |
| Random Forest | 80,835 | 78,386 | 152,184 | 0.928 |
| Gradient Boosting | 89,915 | 88,482 | 160,122 | 0.920 |
| Linear Regression | 122,733 | 119,543 | 220,600 | 0.848 |

The model-selection rule is lowest cross-validation MAE, so **Extra Trees** was saved for the app. Random Forest had the lowest holdout MAE and RMSE and the highest R² on the one test split. The app model is selected using the validation folds, which helps avoid choosing a model based on its performance on the final test set. MAE measures average absolute error, RMSE penalizes large misses more, and R² measures how much target variation the model explains. Results may change with a different dataset or split.

Compared with the earlier feature set, this run's test MAE decreased from about ₹1.39 lakh to ₹79,044 and R² increased from 0.695 to 0.912. This is a useful improvement on this split, not a guarantee of the same performance on newer real-world listings.

## 7. Result and conclusion

The trained pipeline can estimate a used car's historical listed price from the available fields. The interface accepts car details, displays the model estimate in rupees, and includes simple price exploration charts. The result is suitable as a demonstration of a regression workflow, not as a professional appraisal.

## 8. Limitations and future improvement

The dataset is a historical snapshot, and the model does not use location, vehicle condition, service history, or accident records. It predicts listing prices, which may differ from completed sale prices. Future work could add those attributes, tune model parameters, and use newer listings.

## 9. How to reproduce

```bash
pip install -r requirements.txt
python src/train.py
streamlit run app.py
```

The training script regenerates the model, metrics JSON, model comparison CSV, and actual-vs-predicted chart.
