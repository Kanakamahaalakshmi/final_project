import os
import cv2
import json
import numpy as np
import pickle
from pose_utils import extract_landmarks
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

DATASET_PATH = 'YogaPoses'
MODEL_PATH = 'pose_model_rf.pkl'
LOGREG_PATH = 'pose_model_logreg.pkl'
SCALER_PATH = 'scaler.pkl'
ENCODER_PATH = 'label_encoder.pkl'
REF_POSES_PATH = 'reference_poses.json'
METRICS_PATH = 'training_metrics.json'

def train():
    print("Starting Model Training Pipeline...")
    if not os.path.exists(DATASET_PATH):
        print(f"Error: {DATASET_PATH} folder not found.")
        return

    features = []
    labels = []
    classes = [d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))]
    
    # Dictionary to hold all landmarks for a class to compute reference
    class_landmarks = {c: [] for c in classes}

    print("Extracting features (this might take a few minutes depending on dataset size)...")
    total_images = 0
    extracted_images = 0

    for cls in classes:
        cls_dir = os.path.join(DATASET_PATH, cls)
        for img_name in os.listdir(cls_dir):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                total_images += 1
                img_path = os.path.join(cls_dir, img_name)
                # print(f"Processing {img_path}")
                lms = extract_landmarks(img_path)
                if lms is not None:
                    features.append(lms)
                    labels.append(cls)
                    class_landmarks[cls].append(lms)
                    extracted_images += 1

    print(f"Extraction Complete. Found {extracted_images} valid poses out of {total_images} images.")
    
    if len(features) == 0:
        print("No valid features extracted. Exiting.")
        return

    # Compute Reference Poses (Medoid of all valid landmarks per class to preserve skeleton proportions)
    print("Computing Reference Poses...")
    reference_poses = {}
    for cls, lm_list in class_landmarks.items():
        if len(lm_list) > 0:
            avg_lm = np.mean(lm_list, axis=0)
            # Find the actual sample closest to the average
            best_idx = 0
            min_dist = float('inf')
            for i, lm in enumerate(lm_list):
                dist = np.linalg.norm(np.array(lm) - avg_lm)
                if dist < min_dist:
                    min_dist = dist
                    best_idx = i
            reference_poses[cls] = lm_list[best_idx][:132] # ensure strictly 132 features 
            
    with open(REF_POSES_PATH, 'w') as f:
        json.dump(reference_poses, f)

    # Convert to Numpy Arrays
    X = np.array(features)
    y = np.array(labels)

    # Encode Labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Scale Features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)

    # Train Random Forest
    print("Training Random Forest Classifier...")
    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_clf.fit(X_train, y_train)
    rf_preds = rf_clf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_preds)
    rf_report = classification_report(y_test, rf_preds, labels=range(len(le.classes_)), target_names=le.classes_, output_dict=True, zero_division=0)

    # Get Top 20 Features from Random Forest
    importances = rf_clf.feature_importances_
    indices = np.argsort(importances)[::-1]
    top_20_features_indices = indices[:20]
    
    # Feature names based on mediapipe (33 landmarks * 4 attributes)
    mp_pose_names = [
        'nose', 'left_eye_inner', 'left_eye', 'left_eye_outer', 'right_eye_inner', 
        'right_eye', 'right_eye_outer', 'left_ear', 'right_ear', 'mouth_left', 
        'mouth_right', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 
        'left_wrist', 'right_wrist', 'left_pinky', 'right_pinky', 'left_index', 
        'right_index', 'left_thumb', 'right_thumb', 'left_hip', 'right_hip', 
        'left_knee', 'right_knee', 'left_ankle', 'right_ankle', 'left_heel', 
        'right_heel', 'left_foot_index', 'right_foot_index'
    ]
    coords = ['x', 'y', 'z', 'visibility']
    feature_names = [f"{mp_pose_names[i]}_{c}" for i in range(33) for c in coords]
    top_20_features = [(feature_names[i], float(importances[i])) for i in top_20_features_indices]

    # Train Logistic Regression
    print("Training Logistic Regression Model...")
    logreg_clf = LogisticRegression(max_iter=1000)
    logreg_clf.fit(X_train, y_train)
    logreg_preds = logreg_clf.predict(X_test)
    logreg_acc = accuracy_score(y_test, logreg_preds)

    # Train XGBoost
    print("Training XGBoost Classifier...")
    xgb_clf = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
    xgb_clf.fit(X_train, y_train)
    xgb_preds = xgb_clf.predict(X_test)
    xgb_acc = accuracy_score(y_test, xgb_preds)

    print(f"Random Forest Accuracy: {rf_acc*100:.2f}%")
    print(f"Logistic Regression Accuracy: {logreg_acc*100:.2f}%")
    print(f"XGBoost Accuracy: {xgb_acc*100:.2f}%")

    # Save Models and Metadata
    print("Saving Models and Metrics...")
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(rf_clf, f)
        
    with open(LOGREG_PATH, 'wb') as f:
        pickle.dump(logreg_clf, f)
        
    with open(SCALER_PATH, 'wb') as f:
        pickle.dump(scaler, f)
        
    with open(ENCODER_PATH, 'wb') as f:
        pickle.dump(le, f)
        
    metrics = {
        'dataset_size': extracted_images,
        'rf_accuracy': rf_acc,
        'logreg_accuracy': logreg_acc,
        'xgb_accuracy': xgb_acc,
        'top_20_features': top_20_features,
        'classes': list(le.classes_),
        'rf_report': rf_report
    }
    
    with open(METRICS_PATH, 'w') as f:
        json.dump(metrics, f)

    print("Training Complete!")

if __name__ == "__main__":
    train()
