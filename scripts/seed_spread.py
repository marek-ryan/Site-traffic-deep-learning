"""Test accuracy of the improved model over 20 seeds, on a Keras 3 port of the notebook model.

Per-epoch train and test accuracy go to results/seed_spread.csv.
Needs keras>=3 with a TensorFlow backend, not the pinned notebook stack.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import pandas as pd
from keras import callbacks, initializers, layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from recipe_data import SEED, load_clean, model_frame

ROOT = Path(__file__).resolve().parent.parent
N_SEEDS = 20


def build_model():
    model = keras.Sequential([
        keras.Input((14,)),
        layers.Dense(14, activation="relu", kernel_initializer=initializers.RandomUniform(-0.05, 0.05)),
        layers.Dense(7, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer=keras.optimizers.SGD(0.01), metrics=["accuracy"])
    return model


def main():
    data = model_frame(load_clean(ROOT / "recipe_site_traffic_2212.csv"))
    X = data.drop("traffic_encoded", axis=1).astype("float32")
    y = data["traffic_encoded"].astype("float32")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    majority = y_test.mean() * 100

    scores, history = [], []
    for seed in range(N_SEEDS):
        keras.utils.set_random_seed(seed)
        model = build_model()
        stop = callbacks.EarlyStopping(monitor="val_accuracy", patience=20, mode="max")
        fit = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=50, batch_size=32,
                        verbose=0, callbacks=[stop])
        history.append(pd.DataFrame({
            "seed": seed,
            "epoch": range(1, len(fit.history["accuracy"]) + 1),
            "train_accuracy": fit.history["accuracy"],
            "test_accuracy": fit.history["val_accuracy"],
        }))
        acc = model.evaluate(X_test, y_test, verbose=0)[1] * 100
        n_high = int((model.predict(X_test, verbose=0) > 0.5).sum())
        scores.append(acc)
        print(f"seed {seed:2d}  {acc:.1f}%  predicted High {n_high} of {len(y_test)}", flush=True)

    # A run that does not beat always guessing High has collapsed to the majority class.
    collapsed = [acc for acc in scores if acc <= majority + 0.05]
    rest = [acc for acc in scores if acc > majority + 0.05]
    print(f"always-High baseline {majority:.1f}%")
    print(f"no better than always High: {len(collapsed)} of {N_SEEDS}")
    if rest:
        print(f"other runs: {min(rest):.1f} to {max(rest):.1f}%")
    print(f"mean over all {N_SEEDS}: {sum(scores) / len(scores):.1f}%")

    out = ROOT / "results" / "seed_spread.csv"
    out.parent.mkdir(exist_ok=True)
    pd.concat(history).round(6).to_csv(out, index=False)


if __name__ == "__main__":
    main()
