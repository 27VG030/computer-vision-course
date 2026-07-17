import os
import sys
import wandb
from sklearn.model_selection import train_test_split

# Ensure the script can locate modules in the same directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_dataset
from utils import print_dataset_summary
from preprocessing import detect_and_align_faces
from features import extract_hog_features, extract_facenet_embeddings, reduce_dimensions_pca
from classifiers import evaluate_logistic_regression, evaluate_random_forest, evaluate_xgboost

def main():
    # --- W&B Initialization ---
    # Start a new run to track this specific comparison experiment
    wandb.init(
        project="cv-assignment-1",
        name="feature-comparison-baselines",
        config={
            "detector": "mtcnn",
            "pca_components": 20,
            "test_size": 0.25,
            "random_state": 42
        }
    )

    # Local relative paths pointing to your data folder
    base_data_dir = os.path.join("data", "kul-computer-vision-ga-1-2025")
    train_csv = os.path.join(base_data_dir, "train_set.csv")
    test_csv = os.path.join(base_data_dir, "test_set.csv")
    train_dir = os.path.join(base_data_dir, "train")
    test_dir = os.path.join(base_data_dir, "test")

    print("--- Step 0: Loading Data ---")
    train, test = load_dataset(train_csv, test_csv, train_dir, test_dir)
    print_dataset_summary(train, test)
    
    print("\n--- Step 1: Preprocessing & Alignment ---")
    train_faces = detect_and_align_faces(train['img'])
    test_faces = detect_and_align_faces(test['img'])

    print("\n--- Step 2: Extracting Features ---")
    # Extract HOG & FaceNet Features
    train_hog = extract_hog_features(train_faces)
    test_hog = extract_hog_features(test_faces)
    
    train_fn = extract_facenet_embeddings(train_faces)
    test_fn = extract_facenet_embeddings(test_faces)

    # Dimensionality Reduction on HOG descriptors using tracked config
    train_hog_pca, test_hog_pca = reduce_dimensions_pca(
        train_hog, 
        test_hog, 
        n_components=wandb.config.pca_components 
    )

    y = train['class'].values
    
    # Split for FaceNet
    X_train_fn, X_val_fn, y_train, y_val = train_test_split(
        train_fn, y, test_size=wandb.config.test_size, stratify=y, random_state=wandb.config.random_state
    )
    
    # Split for HOG + PCA
    # Note: Since random_state and stratify are identical, y_train and y_val will perfectly match
    X_train_hog, X_val_hog, _, _ = train_test_split(
        train_hog_pca, y, test_size=wandb.config.test_size, stratify=y, random_state=wandb.config.random_state
    )

    print("\n--- Step 3: Evaluating Models ---")
    
    # FaceNet Benchmarks
    fn_lr_acc, _ = evaluate_logistic_regression(X_train_fn, y_train, X_val_fn, y_val)
    fn_rf_acc, _ = evaluate_random_forest(X_train_fn, y_train, X_val_fn, y_val)
    fn_xgb_acc, _ = evaluate_xgboost(X_train_fn, y_train, X_val_fn, y_val)

    # HOG + PCA Benchmarks
    hog_lr_acc, _ = evaluate_logistic_regression(X_train_hog, y_train, X_val_hog, y_val)
    hog_rf_acc, _ = evaluate_random_forest(X_train_hog, y_train, X_val_hog, y_val)
    hog_xgb_acc, _ = evaluate_xgboost(X_train_hog, y_train, X_val_hog, y_val)

    # Terminal Outputs
    print(f"[FaceNet] LogReg: {fn_lr_acc * 100:.2f}% | RF: {fn_rf_acc * 100:.2f}% | XGB: {fn_xgb_acc * 100:.2f}%")
    print(f"[HOG+PCA] LogReg: {hog_lr_acc * 100:.2f}% | RF: {hog_rf_acc * 100:.2f}% | XGB: {hog_xgb_acc * 100:.2f}%")

    # --- W&B Logging ---
    # Send the comprehensive metrics back to your dashboard in a single unified dictionary
    wandb.log({
        "facenet_logistic_regression_acc": fn_lr_acc,
        "facenet_random_forest_acc": fn_rf_acc,
        "facenet_xgboost_acc": fn_xgb_acc,
        "hog_pca_logistic_regression_acc": hog_lr_acc,
        "hog_pca_random_forest_acc": hog_rf_acc,
        "hog_pca_xgboost_acc": hog_xgb_acc
    })
    
    # Gracefully close the run
    wandb.finish()

if __name__ == "__main__":
    main()