# Recipe site traffic prediction

A Keras network that predicts which recipes bring a recipe site high traffic when featured on its homepage. It lifts test accuracy from 62.6% for a baseline network to 72.1%. Recipe category predicts traffic best.

![High-traffic share by recipe category, next to the number of recipes in each](images/category_traffic.png)

**In short**

- Category matters most: over 90% of Vegetable, Potato and Pork recipes bring high traffic.
- The three biggest categories do worst: about 30% of their recipes bring high traffic.
- The network scores 72.1% on test, 11 points above always guessing high traffic.

## The brief

I built this as the case study in a data science course, which supplied the brief and dataset. The product team features one recipe a day on the homepage. A popular pick lifts traffic to the rest of the site by up to 40%. The ask: predict high-traffic recipes, with 80% of those predictions right.

## Findings

### Category

- Chicken, Breakfast and Beverages, the most common categories, had high traffic in only 107 of 361 recipes.
- Rough what-if: if those 361 recipes brought high traffic at the Vegetable, Potato and Pork rate, about 340 would, instead of the current 107.

### Nutrition and servings

![High-traffic share by category, nutrient quarter and servings](images/feature_spread.png)

- Nutrients and servings barely relate to high traffic: correlations of -0.08 to 0.08.
- The one dip is the lowest protein quarter, at 43.3% high traffic. Beverages pull it down: without them it is 69.7%.

### The model

![Baseline and improved accuracy against the always-High score](images/model_accuracy.png)

| Model | Train acc | Test acc |
|---|---|---|
| Baseline | 72.2% | 62.6% |
| Improved | 77.1% | 72.1% |

Evaluation cell, 179 test recipes: accuracy 73.2%, precision 75.6%, recall 82.6% and F1 78.9%.

- The brief's 80% target is precision, which keeps low-traffic recipes off the homepage. At 75.6% the model falls short.
- The notebook ran out of order, so the 73.2% evaluation predates the table's 72.1% run.

### Run to run

![Test accuracy per epoch for 20 runs, 16 in blue, 4 in orange at the always-High score](images/seed_runs.png)

The notebook sets no TensorFlow seed, so each training run scores differently. I retrained the improved model on 20 seeds in a Keras 3 port.

- 4 collapse to the always-High score of 60.9%.
- The rest end at 67.0 to 73.2%.
- Mean over all 20: 69.6%, the fairer figure.

## What I would tell the product team

- Focus on Vegetable, Potato and Pork recipes.
- Limit Chicken and Breakfast.
- Stop making Beverages recipes.

## What I would change

- Early stopping validates on the test set, so 72 to 73% is a bit optimistic.
- The best-epoch checkpoint is never loaded, so the last epoch gets evaluated.
- With no TensorFlow seed, quote the mean over seeds.
- A category-only rule or logistic regression is the baseline to beat.

## How it works

1. `Recipe_DL.ipynb` explores traffic by category and nutrient.
2. Features: nutrients, servings, one-hot category. 716 train, 179 test.
3. Baseline: one hidden layer of 14 ReLU units, Adam.
4. Improved: standardized features, layers of 14 and 7 units, SGD, early stopping.
5. `GridSearchCV` over 243 combinations, 3 folds each, picks the improved model's settings.

## Run it

The notebook needs the old Keras 2.2 stack pinned in `requirements.txt`:

```bash
git clone https://github.com/marek-ryan/Site-traffic-deep-learning.git
cd Site-traffic-deep-learning
conda create -n recipe-dl -c conda-forge python=3.7
conda activate recipe-dl
pip install -r requirements.txt
jupyter notebook Recipe_DL.ipynb
```

- `python scripts/make_figures.py` rebuilds the README figures.
- `python scripts/seed_spread.py` rebuilds `results/seed_spread.csv` and needs `keras>=3`.
- Skip the grid search (729 models): the improved model cell hard-codes the best parameters.

## Data

`recipe_site_traffic_2212.csv`: 947 recipes, 895 after cleaning (535 High, 360 Low).

- `high_traffic` only marks High, so 373 blanks became Low.
- 52 recipes without nutrition data are dropped.
- "Chicken Breast" is not a documented category, so it joins "Chicken".
- Servings like "4 as a snack" become 4.

## Stack

Python, Keras 2.2 on TensorFlow 1.15, scikit-learn, pandas, NumPy, matplotlib, seaborn.

## Files

```
Recipe_DL.ipynb                 analysis
recipe_site_traffic_2212.csv    dataset
requirements.txt                notebook pins
scripts/make_figures.py         rebuilds images/ except training_curves.png
scripts/recipe_data.py          shared cleaning steps
scripts/seed_spread.py          20-seed Keras 3 port
results/seed_spread.csv         train and test accuracy per seed and epoch
images/                         README figures, training curves, correlation matrix
```
