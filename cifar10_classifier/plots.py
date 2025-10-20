from pathlib import Path
import typer
from loguru import logger
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import pickle

from cifar10_classifier.config import FIGURES_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR

app = typer.Typer()


def plot_confusion_matrix(true_labels, predicted_labels, output_path,labels ,title="Confusion Matrix"):
    cm = confusion_matrix(true_labels, predicted_labels)
    plt.figure(figsize=(10, 10))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.savefig(output_path)
    plt.close()

@app.command()
def main(
    predictions_dir: Path = PROCESSED_DATA_DIR,
    features_flatten_path: Path = PROCESSED_DATA_DIR / "test_features_flatten.npz",
    features_hog_path: Path = PROCESSED_DATA_DIR / "test_features_hog.npz",
    features_lbp_path: Path = PROCESSED_DATA_DIR / "test_features_lbp.npz",
    raw_data_dir: Path = RAW_DATA_DIR,
):
        # Load labels
        logger.info("Loading labels...")
        with open(raw_data_dir / "batches.meta", "rb") as f:
            labels = pickle.load(f, encoding='bytes')[b'label_names']
            labels = [label.decode("utf-8") for label in labels]

        # Load predictions
        logger.info("Loading predictions...")
        flatten_logistic_predictions = np.load(predictions_dir / "flatten_logistic_predictions.npy")
        flatten_knn_predictions = np.load(predictions_dir / "flatten_knn_predictions.npy")
        flatten_rf_predictions = np.load(predictions_dir / "flatten_rf_predictions.npy")

        hog_logistic_predictions = np.load(predictions_dir / "hog_logistic_predictions.npy")
        hog_knn_predictions = np.load(predictions_dir / "hog_knn_predictions.npy")
        hog_rf_predictions = np.load(predictions_dir / "hog_rf_predictions.npy")

        lbp_logistic_predictions = np.load(predictions_dir / "lbp_logistic_predictions.npy")
        lbp_knn_predictions = np.load(predictions_dir / "lbp_knn_predictions.npy")
        lbp_rf_predictions = np.load(predictions_dir / "lbp_rf_predictions.npy")

        # Load labels
        logger.info("Loading labels...")
        _, flatten_labels = np.load(features_flatten_path).values()
        _, hog_labels = np.load(features_hog_path).values()
        _, lbp_labels = np.load(features_lbp_path).values()

        # Log their accuracies
        logger.info("Calculating accuracies...")
        flatten_logistic_accuracy = (flatten_logistic_predictions == flatten_labels).mean()
        flatten_knn_accuracy = (flatten_knn_predictions == flatten_labels).mean()
        flatten_rf_accuracy = (flatten_rf_predictions == flatten_labels).mean()

        hog_logistic_accuracy = (hog_logistic_predictions == hog_labels).mean()
        hog_knn_accuracy = (hog_knn_predictions == hog_labels).mean()
        hog_rf_accuracy = (hog_rf_predictions == hog_labels).mean()

        lbp_logistic_accuracy = (lbp_logistic_predictions == lbp_labels).mean()
        lbp_knn_accuracy = (lbp_knn_predictions == lbp_labels).mean()
        lbp_rf_accuracy = (lbp_rf_predictions == lbp_labels).mean()

        logger.info(f"Flatten Logistic Regression accuracy: {flatten_logistic_accuracy}")
        logger.info(f"Flatten KNN accuracy: {flatten_knn_accuracy}")
        logger.info(f"Flatten Random Forest accuracy: {flatten_rf_accuracy}")

        logger.info(f"HOG Logistic Regression accuracy: {hog_logistic_accuracy}")
        logger.info(f"HOG KNN accuracy: {hog_knn_accuracy}")
        logger.info(f"HOG Random Forest accuracy: {hog_rf_accuracy}")

        logger.info(f"LBP Logistic Regression accuracy: {lbp_logistic_accuracy}")
        logger.info(f"LBP KNN accuracy: {lbp_knn_accuracy}")
        logger.info(f"LBP Random Forest accuracy: {lbp_rf_accuracy}")

        # Plot confusion matrix and save them in cifar10_classifier/reports/figures
        logger.info("Plotting confusion matrix...")
        plot_confusion_matrix(flatten_labels, flatten_logistic_predictions, FIGURES_DIR / "flatten_logistic_confusion_matrix.png",labels, title="Flatten Logistic Regression")
        plot_confusion_matrix(flatten_labels, flatten_knn_predictions, FIGURES_DIR / "flatten_knn_confusion_matrix.png",labels, title="Flatten KNN")
        plot_confusion_matrix(flatten_labels, flatten_rf_predictions, FIGURES_DIR / "flatten_rf_confusion_matrix.png",labels, title="Flatten Random Forest")

        plot_confusion_matrix(hog_labels, hog_logistic_predictions, FIGURES_DIR / "hog_logistic_confusion_matrix.png",labels, title="HOG Logistic Regression")
        plot_confusion_matrix(hog_labels, hog_knn_predictions, FIGURES_DIR / "hog_knn_confusion_matrix.png",labels, title="HOG KNN")
        plot_confusion_matrix(hog_labels, hog_rf_predictions, FIGURES_DIR / "hog_rf_confusion_matrix.png",labels, title="HOG Random Forest")

        plot_confusion_matrix(lbp_labels, lbp_logistic_predictions, FIGURES_DIR / "lbp_logistic_confusion_matrix.png",labels, title="LBP Logistic Regression")
        plot_confusion_matrix(lbp_labels, lbp_knn_predictions, FIGURES_DIR / "lbp_knn_confusion_matrix.png",labels, title="LBP KNN")
        plot_confusion_matrix(lbp_labels, lbp_rf_predictions, FIGURES_DIR / "lbp_rf_confusion_matrix.png",labels, title="LBP Random Forest")

        logger.success("Confusion matrices plotted successfully.")


if __name__ == "__main__":
    app()
