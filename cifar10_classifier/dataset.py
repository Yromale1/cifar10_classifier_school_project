from pathlib import Path
import typer
from loguru import logger
from tqdm import tqdm
import pickle
import numpy as np

from cifar10_classifier.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

app = typer.Typer()

@app.command()
def main(
    raw_data_dir: Path = RAW_DATA_DIR,
    processed_data_dir: Path = PROCESSED_DATA_DIR,
):
    logger.info("Processing data...")

    # If data is already processed, skip
    if (processed_data_dir / "train.npz").exists() and (processed_data_dir / "test.npz").exists():
        logger.info("Data already processed. Skipping.")
        return

    train_images = []
    train_labels = []

    # Load the training batches
    for i in range(1, 6):
        with open(raw_data_dir / f"data_batch_{i}", "rb") as f:
            batch = pickle.load(f, encoding='bytes')
        train_images.append(batch[b'data'])
        train_labels.extend(batch[b'labels'])

    train_images = np.vstack(train_images).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    train_labels = np.array(train_labels)

    # Load the test batch
    with open(raw_data_dir / "test_batch", "rb") as f:
        test = pickle.load(f, encoding='bytes')

    test_images = test[b'data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    test_labels = np.array(test[b'labels'])

    # Save the processed data
    processed_data_dir.mkdir(parents=True, exist_ok=True)
    np.savez(processed_data_dir / "train.npz", images=train_images, labels=train_labels)
    np.savez(processed_data_dir / "test.npz", images=test_images, labels=test_labels)

    logger.info("Data processed.")

if __name__ == "__main__":
    app()