import os
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data import NUM_COLS, load_data


MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))


def make_prep():
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["sex"]),
    ])


def make_pipeline():
    return Pipeline([
        ("prep", make_prep()),
        ("model", RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42)),
    ])


def print_metrics(y_test, pred):
    print(f"MAE: {mean_absolute_error(y_test, pred):.3f}")
    print(f"RMSE: {root_mean_squared_error(y_test, pred):.3f}")


def save_model(model):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    f = NamedTemporaryFile(dir=MODEL_PATH.parent, suffix=".tmp", delete=False)
    temp_path = Path(f.name)
    try:
        with f:
            pickle.dump(model, f)
        temp_path.replace(MODEL_PATH)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Модель сохранена в {MODEL_PATH}")


def main():
    df = load_data()
    x = df.drop(columns="rings")
    y = df["rings"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )
    model = make_pipeline()
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    print(f"Строк: {len(df)}, train: {len(x_train)}, test: {len(x_test)}")
    print_metrics(y_test, pred)
    save_model(model)


if __name__ == "__main__":
    main()
