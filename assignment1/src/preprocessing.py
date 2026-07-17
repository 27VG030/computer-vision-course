import numpy as np
from mtcnn import MTCNN
from deepface.modules import detection

def detect_and_align_faces(df_column):
    """
    Iterates through the data frame image arrays, detects the face 
    using MTCNN, and aligns/crops it using DeepFace's backend modules.
    """
    detector = MTCNN()
    processed_faces = []
    
    for img_array in df_column:
        try:
            # DeepFace module detection and alignment using MTCNN backend
            face_objs = detection.extract_faces(
                img_path=img_array,
                detector_backend='mtcnn',
                enforce_detection=False,
                align=True
            )
            if len(face_objs) > 0:
                # Extract pixel array of the first detected face
                face_img = face_objs[0]['face']
                # Ensure values are scaled back to 0-255 uint8 format for feature extractors
                if face_img.max() <= 1.0:
                    face_img = (face_img * 255).astype(np.uint8)
                processed_faces.append(face_img)
            else:
                processed_faces.append(img_array)
        except Exception:
            processed_faces.append(img_array)
            
    return processed_faces