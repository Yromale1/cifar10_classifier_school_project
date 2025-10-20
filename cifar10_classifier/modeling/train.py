from pathlib import Path
import typer
from loguru import logger
import numpy as np
from tqdm import tqdm
import pickle
import cupy as cp
import cuml
from cuml.ensemble import RandomForestClassifier as cuRF
from cuml.neighbors import KNeighborsClassifier as cuKNN
from cuml.linear_model import LogisticRegression as cuLR
from sklearn.model_selection import ParameterGrid, train_test_split
from cifar10_classifier.config import MODELS_DIR, PROCESSED_DATA_DIR

app = typer.Typer()

def load_data(features_path: str):
    """
    Load features and labels from a .npz file.

    Args:
        features_path (str or Path): Path to .npz file containing 'features' and 'labels'.

    Returns:
        tuple: (X, y) where X is a NumPy array of features, y is a NumPy array of labels.
    """
    data = np.load(features_path)
    X = data['features']
    y = data['labels']
    return X, y

def gpu_grid_search(model_cls, param_grid, X_train, y_train, X_test, y_test):
    """
    Simple GPU grid search for cuML models
    """
    best_score = 0
    best_params = None
    best_model = None

    # Move data to GPU
    X_train_gpu = cp.array(X_train)
    y_train_gpu = cp.array(y_train)
    X_test_gpu = cp.array(X_test)
    y_test_gpu = cp.array(y_test)

    for params in ParameterGrid(param_grid):
        try:
            model = model_cls(**params)
            model.fit(X_train_gpu, y_train_gpu)
            score = model.score(X_test_gpu, y_test_gpu)
            if score > best_score:
                best_score = score
                best_params = params
                best_model = model
        except Exception as e:
            logger.warning(f"Skipping params {params} due to error: {e}")
            continue

    return best_model, best_params, best_score

def train_and_save_model(X_train, y_train, X_test, y_test, model_name, model_path):
    # Define hyperparameter grids
    RandomForestGrid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [10, 50, 100],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4, 8],
        "max_features": ["log2", "sqrt", None]
    }

    kNNGrid = {
        "n_neighbors": [3, 5, 11, 19],
        "weights": ["uniform"],
        "metric": ["euclidean", "manhattan"],
        "algorithm": ["brute", "auto"],
    }

    LogisticGrid = {
        "C": [0.01, 0.1, 1, 10, 100],
        "penalty": ["l1", "l2"],
        "solver": ["qn"],
        "max_iter": [1000, 5000, 10000],
        "fit_intercept": [True, False],
        "tol": [1e-4, 1e-3, 1e-2]
    }

    if "Random Forest" in model_name:
        model_cls, param_grid = cuRF, RandomForestGrid
    elif "k-NN" in model_name:
        model_cls, param_grid = cuKNN, kNNGrid
    elif "Logistic Regression" in model_name:
        model_cls, param_grid = cuLR, LogisticGrid
    else:
        raise ValueError(f"Unknown model type: {model_name}")

    logger.info(f"Training {model_name} on GPU...")
    model, best_params, best_score = gpu_grid_search(model_cls, param_grid, X_train, y_train, X_test, y_test)

    # Save the best model
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    logger.info(f"{model_name} training complete! Best score: {best_score}, Best params: {best_params}")


@app.command()
def main(
    features_path: Path = PROCESSED_DATA_DIR / "features_flatten.npz",
    hogs_path: Path = PROCESSED_DATA_DIR / "features_hog.npz",
    lbps_path: Path = PROCESSED_DATA_DIR / "features_lbp.npz",
    test_size: float = 0.2,
    random_state: int = 42
):
    # --------------------
    # Flatten features
    # --------------------
    logger.info("Flatten features")
    X, y = load_data(features_path)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    train_and_save_model(X_train, y_train, X_test, y_test, "Flat Logistic Regression", MODELS_DIR / "flat_logistic_model.pkl")
    train_and_save_model(X_train, y_train, X_test, y_test, "Flat k-NN", MODELS_DIR / "flat_knn_model.pkl")
    train_and_save_model(X_train, y_train, X_test, y_test, "Flat Random Forest", MODELS_DIR / "flat_random_forest_model.pkl")

    # --------------------
    # HOG features
    # --------------------
    logger.info("HOG features")
    X, y = load_data(hogs_path)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    train_and_save_model(X_train, y_train, X_test, y_test, "HOG Logistic Regression", MODELS_DIR / "hog_logistic_model.pkl")
    train_and_save_model(X_train, y_train, X_test, y_test, "HOG k-NN", MODELS_DIR / "hog_knn_model.pkl")
    train_and_save_model(X_train, y_train, X_test, y_test, "HOG Random Forest", MODELS_DIR / "hog_random_forest_model.pkl")

    # --------------------
    # LBP features
    # --------------------
    logger.info("LBP features")
    X, y = load_data(lbps_path)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    train_and_save_model(X_train, y_train, X_test, y_test, "LBP Logistic Regression", MODELS_DIR / "lbp_logistic_model.pkl")
    train_and_save_model(X_train, y_train, X_test, y_test, "LBP k-NN", MODELS_DIR / "lbp_knn_model.pkl")
    train_and_save_model(X_train, y_train, X_test, y_test, "LBP Random Forest", MODELS_DIR / "lbp_random_forest_model.pkl")

if __name__ == "__main__":
    app()
