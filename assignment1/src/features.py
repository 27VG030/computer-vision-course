import numpy as np
from cv2 import resize
from skimage.feature import hog
from sklearn.decomposition import PCA
from deepface import DeepFace

def extract_hog_features(images):
    """
    Resizes images to a standard 64x64 matrix and extracts Histogram of 
    Oriented Gradients (HOG) features.[cite: 3]
    """
    hog_features = []
    for img in images:
        gray = resize(img, (64, 64))
        # Handle RGB to Grayscale translation if necessary
        if len(gray.shape) == 3:
            import cv2
            gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
            
        fd = hog(gray, orientations=9, pixels_per_cell=(8, 8), 
                 cells_per_block=(2, 2), visualize=False)
        hog_features.append(fd)
    return np.array(hog_features)

def extract_facenet_embeddings(images):
    """
    Extracts deep 128-dimensional structural embeddings using 
    the pretrained FaceNet model.[cite: 3]
    """
    embeddings = []
    for img in images:
        try:
            embedding_obj = DeepFace.represent(
                img_path=img,
                model_name="FaceNet",
                enforce_detection=False
            )
            embeddings.append(embedding_obj[0]["embedding"])
        except Exception:
            # Fallback array filled with zeros if embedding inference breaks
            embeddings.append(np.zeros(128))
    return np.array(embeddings)

def reduce_dimensions_pca(train_features, test_features, n_components=50):
    """
    Fits a PCA matrix model on the training features and reduces 
    the dimensionality of both sets.[cite: 3]
    """
    pca = PCA(n_components=n_components, random_state=42)
    train_pca = pca.fit_transform(train_features)
    test_pca = pca.transform(test_features)
    return train_pca, test_pca