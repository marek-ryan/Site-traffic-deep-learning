# Recipe Site Traffic Prediction

Predicting which recipes will drive high website traffic using deep learning, to help guide content strategy and increase subscriptions.

## Key Results

- **73% accuracy** on validation data with the improved deep learning model
- Identified recipe categories most likely to generate high traffic
- Baseline → improved model comparison with hyperparameter tuning

## Analysis Overview

1. **Data Cleaning** — Handled missing values, fixed category labels, standardised servings format
2. **EDA** — Correlation analysis, category-level traffic patterns, macronutrient relationships
3. **Deep Learning** — Binary classification (high/low traffic) using TensorFlow with baseline and improved architectures
4. **Evaluation** — Accuracy comparison, prediction distributions, classification metrics

## Dataset

- **900+ recipes** with nutritional data (calories, carbs, sugar, protein), category, and traffic labels
- Binary target: High vs Low traffic

## Technologies

`Python` · `TensorFlow` · `Keras` · `pandas` · `scikit-learn` · `matplotlib` · `seaborn`

## Project Structure

```
├── Recipe_DL.ipynb                    # Main analysis notebook
├── recipe_site_traffic_2212.csv       # Dataset
├── correlation.png                    # Correlation matrix visualisation
├── Recipe Site Traffic Assignment.pdf # Original brief
└── README.md
``` 
