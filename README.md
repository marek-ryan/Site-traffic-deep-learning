# Recipe site traffic prediction

Predicting which recipes bring high traffic when featured on a recipe site's homepage. Data cleaning on 947 recipes, then EDA and a Keras neural network tuned with a 243-combination grid search. The improved network lifts test accuracy from the baseline's 62.6% to 72.1%, and category carries most of the signal: Vegetable, Potato and Pork recipes bring high traffic over 90% of the time.

![High-traffic rate by recipe category](images/category_traffic.png)

## The problem

The product team picks one recipe for the homepage each day. The brief says a popular pick lifts traffic to the rest of the site by up to 40%, and more traffic means more subscriptions. They asked for two things:

- Predict which recipes lead to high traffic.
- Get the high-traffic predictions right 80% of the time.

## Findings

- Category is the signal. Vegetable (98.7%), Potato (94.0%) and Pork (90.4%) recipes almost always bring high traffic.
- The three most common categories are the three worst: Chicken 42.3%, Breakfast 31.1%, Beverages 5.4%. Together they are 361 of the 895 recipes and only 107 of them had high traffic.
- If those 361 slots went to recipes performing like the top three categories (94.4% on average), about 340 would be high traffic instead of 107. A rough what-if: it assumes the category rate carries over to new recipes.
- Nutrition and servings barely matter. Calories, carbohydrate, sugar, protein and servings each correlate with the label at -0.08 to 0.08.
- The one dip, low-protein recipes at 43.3%, is Beverages again. All 92 sit in the lowest protein quarter, and without them that quarter is at 69.7%.
- The improved network gets 72.1% test accuracy against 62.6% for the baseline. Always guessing High gets 60.9% on the same split.

![High-traffic share by category, nutrient quarter and servings](images/feature_spread.png)

Recommendation from the analysis: focus on Vegetable, Potato and Pork recipes, limit Chicken and Breakfast, and stop making Beverages recipes.

## Data

I built this as the practical case study in a data science course; the brief and the dataset come from the course.

`recipe_site_traffic_2212.csv`, 947 recipes with calories, carbohydrate, sugar, protein, category, servings and a `high_traffic` flag.

- `high_traffic` is only filled in for High, so I set the 373 blanks to Low.
- 52 recipes have no nutrition data at all. Dropping them leaves 895: 535 High, 360 Low.
- "Chicken Breast" is not one of the 10 documented categories, so I merged it into "Chicken".
- 3 servings values read "4 as a snack" or "6 as a snack", so I cut them to the number and cast them to int.

## How it works

Everything is in `Recipe_DL.ipynb`.

1. Cleaning, as above.
2. EDA: correlation matrix, traffic by category, macronutrients vs calories.
3. Features: the 4 nutrients, servings and one-hot category (`drop_first`), 14 columns. 80/20 split with `random_state=8`, 716 train and 179 test.
4. Baseline: one hidden layer of 14 ReLU units, sigmoid output, Adam, 50 epochs on raw features.
5. Improved model: standardized features, two hidden layers (14 and 7 units, 323 parameters), SGD. Hyperparameters from a 3-fold `GridSearchCV` over optimizer, initializer, epochs, batch size and layer width, 243 combinations. Early stopping on validation accuracy with patience 20.

Best grid search parameters: SGD, uniform init, 14 units, batch size 32, 50 epochs.

## Results

![Baseline vs improved model accuracy](images/model_accuracy.png)

| Model | Train acc | Test acc |
|---|---|---|
| Baseline | 72.2% | 62.6% |
| Improved | 77.1% | 72.1% |

Evaluation cell on the 179 test recipes:

- Accuracy 73.2%, precision 75.6%, recall 82.6%, F1 78.9%.
- 119 recipes flagged High, 90 of them were. 19 high-traffic recipes missed, 29 low-traffic ones let through.
- Against the 80% target, recall clears it and precision does not. If the goal is not putting a dud on the homepage, precision is the number that counts.

The notebook was run out of order. This cell ran before the final training run in the table, so its 73.2% comes from an earlier run than the 72.1%.

![Training curves from the notebook](images/training_curves.png)

The right panel is the improved model, called the comparison model in the notebook. The baseline's test accuracy is noisy and stays well under train. The improved model flattens after roughly 10 epochs, test accuracy peaks around epoch 12, and early stopping ends it at 32.

## What I would change

- The test set is also the validation set for early stopping, so 72 to 73% is a bit optimistic. A separate validation split fixes that.
- The checkpoint saves the best epoch but nothing loads it back, so the evaluated model is the last epoch.
- Runs are not seeded on the TensorFlow side. Over 20 seeds on a current Keras port (`scripts/seed_spread.py`), 4 runs collapsed to predicting High for all or nearly all recipes (60.9%, the always-High score) and the other 16 scored 67.0 to 73.2% on the same test split. The mean over all 20 is 69.6%, the fairer number to quote.
- Category carries most of the signal. A category-only rule or logistic regression is the baseline worth beating, not just a one-layer network.

## Run it

The notebook dates from Python 3.6 and standalone Keras before 2.3. It uses `keras.wrappers.scikit_learn` and the old `acc` history keys, both gone from current Keras, so it needs the old stack. It runs top to bottom on the pins in `requirements.txt`:

```bash
git clone https://github.com/marek-ryan/Site-traffic-deep-learning.git
cd Site-traffic-deep-learning
conda create -n recipe-dl -c conda-forge python=3.7
conda activate recipe-dl
pip install -r requirements.txt
jupyter notebook Recipe_DL.ipynb
```

Rebuild the README figures with `python scripts/make_figures.py`. It uses Noto Sans if installed and falls back to the default font otherwise.

The grid search cell trains 729 models (243 combinations x 3 folds) plus a refit, at 50 to 150 epochs each. The improved model cell hard-codes the best parameters, so the grid search can be skipped.

## Stack

Python, Keras 2.2 on TensorFlow 1.15, scikit-learn (`GridSearchCV`, `StandardScaler`), pandas, NumPy, matplotlib, seaborn.

## Files

```
Recipe_DL.ipynb                 analysis, cleaning to evaluation
recipe_site_traffic_2212.csv    dataset
requirements.txt                pinned environment the notebook runs on
scripts/make_figures.py         rebuilds every figure in images/ except training_curves.png
scripts/recipe_data.py          the notebook's cleaning steps, shared by both scripts
scripts/seed_spread.py          improved model over 20 seeds, Keras 3 port (needs keras>=3)
images/                         README figures and the correlation matrix
```
