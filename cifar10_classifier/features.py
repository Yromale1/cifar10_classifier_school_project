from pathlib import Path
import numpy as np
import typer
from loguru import logger
from tqdm import tqdm
from skimage.feature import hog, local_binary_pattern
import cv2

from cifar10_classifier.config import PROCESSED_DATA_DIR

app = typer.Typer()

def flatten_images(images):
    return images.reshape(images.shape[0], -1)

def extract_hog_features(images):
    features = []
    for image in tqdm(images, desc="Extracting HOG features"):
        feature = hog(image, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys', channel_axis=-1)
        features.append(feature)
    return np.array(features)

def extract_lbp_features(images, P=8, R=1.0):
    features = []
    for image in tqdm(images, desc="Extracting LBP features"):
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        feature = local_binary_pattern(gray_image, P, R).flatten()
        features.append(feature)
    return np.array(features)

@app.command()
def main(
    input_path: Path = PROCESSED_DATA_DIR / "train.npz",
    test_input_path: Path = PROCESSED_DATA_DIR / "test.npz",
    output_flatten_path: Path = PROCESSED_DATA_DIR / "features_flatten.npz",
    output_hog_path: Path = PROCESSED_DATA_DIR / "features_hog.npz",
    output_lbp_path: Path = PROCESSED_DATA_DIR / "features_lbp.npz",
    output_test_flatten_path: Path = PROCESSED_DATA_DIR / "test_features_flatten.npz",
    output_test_hog_path: Path = PROCESSED_DATA_DIR / "test_features_hog.npz",
    output_test_lbp_path: Path = PROCESSED_DATA_DIR / "test_features_lbp.npz",
):
    logger.info("Generating features...")
    
    # If features are already generated, skip
    if output_flatten_path.exists() and output_hog_path.exists() and output_lbp_path.exists() and output_test_flatten_path.exists() and output_test_hog_path.exists() and output_test_lbp_path.exists():
        logger.info("Features already generated. Skipping.")
        return

    logger.info("Loading dataset...")
    data = np.load(input_path)
    images, labels = data['images'], data['labels']

    # Generate features using flattening
    logger.info("Generating flattened features...")
    flatten_features = flatten_images(images)
    logger.info(f"Saving flattened features to {output_flatten_path}...")
    np.savez(output_flatten_path, features=flatten_features, labels=labels)
    logger.success("Flattened features generation complete.")

    # Generate features using HOG
    logger.info("Generating HOG features...")
    hog_features = extract_hog_features(images)
    logger.info(f"Saving HOG features to {output_hog_path}...")
    np.savez(output_hog_path, features=hog_features, labels=labels)
    logger.success("HOG features generation complete.")

    # Generate features using LBP
    logger.info("Generating LBP features...")
    lbp_features = extract_lbp_features(images)
    logger.info(f"Saving LBP features to {output_lbp_path}...")
    np.savez(output_lbp_path, features=lbp_features, labels=labels)
    logger.success("LBP features generation complete.")

    # Load test dataset
    test_data = np.load(test_input_path)
    test_images, test_labels = test_data['images'], test_data['labels']

    # Generate features using flattening
    logger.info("Generating flattened features for test dataset...")
    test_flatten_features = flatten_images(test_images)
    logger.info(f"Saving flattened features to {output_test_flatten_path}...")
    np.savez(output_test_flatten_path, features=test_flatten_features, labels=test_labels)
    logger.success("Flattened features generation complete.")

    # Generate features using HOG
    logger.info("Generating HOG features for test dataset...")
    test_hog_features = extract_hog_features(test_images)
    logger.info(f"Saving HOG features to {output_test_hog_path}...")
    np.savez(output_test_hog_path, features=test_hog_features, labels=test_labels)
    logger.success("HOG features generation complete.")

    # Generate features using LBP
    logger.info("Generating LBP features for test dataset...")
    test_lbp_features = extract_lbp_features(test_images)
    logger.info(f"Saving LBP features to {output_test_lbp_path}...")
    np.savez(output_test_lbp_path, features=test_lbp_features, labels=test_labels)
    logger.success("LBP features generation complete.")


if __name__ == "__main__":
    app()
