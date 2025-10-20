from pathlib import Path
import typer
from loguru import logger
from tqdm import tqdm
import pickle
import numpy as np
import os

from cifar10_classifier.config import MODELS_DIR, PROCESSED_DATA_DIR

app = typer.Typer()

def load_data(features_path):
    data = np.load(features_path)
    return data['features'], data['labels']

def load_model(model_path):
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return model

@app.command()
def main(
    predictions_dir: Path = PROCESSED_DATA_DIR,
    features_flatten_path: Path = PROCESSED_DATA_DIR / "test_features_flatten.npz",
    features_hog_path: Path = PROCESSED_DATA_DIR / "test_features_hog.npz",
    features_lbp_path: Path = PROCESSED_DATA_DIR / "test_features_lbp.npz",
):
    
    logger.info("Predicting...")

    # Load features and labels
    logger.info("Loading features and labels...")
    flatten_features, flatten_labels = load_data(features_flatten_path)
    hog_features, hog_labels = load_data(features_hog_path)
    lbp_features, lbp_labels = load_data(features_lbp_path)

    # Load models
    logger.info("Loading models...")
    flatten_logistic_model = load_model(MODELS_DIR / "flat_logistic_model.pkl")
    flatten_knn_model = load_model(MODELS_DIR / "flat_knn_model.pkl")
    flatten_rf_model = load_model(MODELS_DIR / "flat_random_forest_model.pkl")
    
    hog_logistic_model = load_model(MODELS_DIR / "hog_logistic_model.pkl")
    hog_knn_model = load_model(MODELS_DIR / "hog_knn_model.pkl")
    hog_rf_model = load_model(MODELS_DIR / "hog_random_forest_model.pkl")

    lbp_logistic_model = load_model(MODELS_DIR / "lbp_logistic_model.pkl")
    lbp_knn_model = load_model(MODELS_DIR / "lbp_knn_model.pkl")
    lbp_rf_model = load_model(MODELS_DIR / "lbp_random_forest_model.pkl")

    # Print the name of the models and their parameters
    logger.info("Model names and their parameters:")
    logger.info(f"HOG k-NN: {hog_knn_model}")
    logger.info(f"HOG Random Forest: {hog_rf_model}")
    logger.info(f"LBP Logistic Regression: {lbp_logistic_model}")
    logger.info(f"LBP k-NN: {lbp_knn_model}")


    # Predict
    logger.info("Predicting...")
    flatten_logistic_predictions = flatten_logistic_model.predict(flatten_features)
    flatten_knn_predictions = flatten_knn_model.predict(flatten_features)
    flatten_rf_predictions = flatten_rf_model.predict(flatten_features)

    hog_logistic_predictions = hog_logistic_model.predict(hog_features)
    hog_knn_predictions = hog_knn_model.predict(hog_features)
    hog_rf_predictions = hog_rf_model.predict(hog_features)

    lbp_logistic_predictions = lbp_logistic_model.predict(lbp_features)
    lbp_knn_predictions = lbp_knn_model.predict(lbp_features)
    lbp_rf_predictions = lbp_rf_model.predict(lbp_features)

    # Save predictions
    logger.info("Saving predictions...")
    np.save(predictions_dir / "flatten_logistic_predictions.npy", flatten_logistic_predictions)
    np.save(predictions_dir / "flatten_knn_predictions.npy", flatten_knn_predictions)
    np.save(predictions_dir / "flatten_rf_predictions.npy", flatten_rf_predictions)

    np.save(predictions_dir / "hog_logistic_predictions.npy", hog_logistic_predictions)
    np.save(predictions_dir / "hog_knn_predictions.npy", hog_knn_predictions)
    np.save(predictions_dir / "hog_rf_predictions.npy", hog_rf_predictions)

    np.save(predictions_dir / "lbp_logistic_predictions.npy", lbp_logistic_predictions)
    np.save(predictions_dir / "lbp_knn_predictions.npy", lbp_knn_predictions)
    np.save(predictions_dir / "lbp_rf_predictions.npy", lbp_rf_predictions)
    logger.info("Done!")
    


if __name__ == "__main__":
    app()
