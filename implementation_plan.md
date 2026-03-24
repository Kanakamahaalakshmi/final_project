# Home-Based Physiotherapy System Implementation Plan

## Problem Statement
We need an interactive Streamlit web application for a home-based physiotherapy system that allows Patients to upload exercise videos, Physiotherapists to analyze them at 5 FPS, and Admins to manage users and view AI model performance. The system uses MediaPipe for pose detection and Logistic Regression/Random Forest for classification. It must provide AI-generated feedback, stick figure comparisons for incorrect poses, and manual feedback capabilities.

## User Review Required
> [!IMPORTANT]
> - Do you have any specific preferences for the Database? I plan to use SQLite for simplicity to store user credentials, feedback, and video request metadata.
> - The dataset is in `YogaPoses` folder. I will build a pre-processing script to extract landmarks and train the models. Is `YogaPoses` structured with subfolders for each pose class (e.g., `YogaPoses/Downdog/img1.jpg`)?
> - For the real-time AI feedback and top 20 features extraction, I will use Random Forest feature importances and basic joint angle heuristics.

## Proposed Changes

### Core Architecture & Database
#### [NEW] [database.py](file:///c:/Users/Nani/Downloads/Project/database.py)(file:///c:/Users/Nani/Downloads/Project/database.py)
- Create SQLite tables: [users](file:///c:/Users/Nani/Downloads/Project/database.py#75-82) (id, role, username, password), [requests](file:///c:/Users/Nani/Downloads/Project/database.py#132-146) (id, patient_id, physio_id, video_path, status, ai_feedback, physio_feedback, model_features, matched_frame_path, is_correct).
- Functions to create user, authenticate, fetch users by role, save/update requests.

### Model Training Pipeline
#### [NEW] [train_model.py](file:///c:/Users/Nani/Downloads/Project/train_model.py)(file:///c:/Users/Nani/Downloads/Project/train_model.py)
- Loop through the `YogaPoses` folder.
- Use MediaPipe Pose to extract 33 landmarks -> 132 features (x, y, z, visibility) per image.
- Train a `RandomForestClassifier` and `LogisticRegression` combo.
- Extract the top 20 most important features from Random Forest.
- Save the trained models, the LabelEncoder, and a dictionary of "reference poses" (average landmark coordinates for each class) for the stick figure comparison.
- Generate an evaluation report (accuracy, confusion matrix) to display in the Admin page.

### Video Processing & Pose Utilities
#### [MODIFY] [pose_utils.py](file:///C:/Users/Nani/Downloads/Project/pose_utils.py)(file:///c:/Users/Nani/Downloads/Project/pose_utils.py)
- [process_video(video_path, fps=5)](file:///c:/Users/Nani/Downloads/Project/pose_utils.py#36-88): Extracts frames at 5 FPS. If no human is detected using MediaPipe and OpenCV HOG in early frames, raises "Invalid Video".
- **Auto-Mirroring Logic**: Add function `mirror_landmarks(lms)` that flips the x-coordinate of the reference landmarks based on the user's facing direction (using simple shoulder x-coordinate checks).
- [draw_stick_figure_comparison(user_landmarks, reference_landmarks, is_correct, file_path)](file:///C:/Users/Nani/Downloads/Project/pose_utils.py#115-149): Draws the user's skeleton and the potentially mirrored reference skeleton side-by-side on a black background.
- [generate_ai_feedback(user_landmarks, reference_landmarks)](file:///c:/Users/Nani/Downloads/Project/pose_utils.py#150-191): Analyzes differences in key angles/distances to provide text feedback.

### UI App - Streamlit
#### [MODIFY] [app.py](file:///C:/Users/Nani/Downloads/Project/app.py)(file:///c:/Users/Nani/Downloads/Project/app.py)
- **App Entry Point**: Integrates Streamlit Option Menu for a horizontal navbar.
- **Auth System**: Login and Signup functionality.
- **Admin Dashboard**: Shows all patients and physiotherapists. Displays metrics.
- **Patient Dashboard**:
  - Video Uploader.
  - Dropdown to select a specific physiotherapist.
  - **Multi-Pose Detection (Temporal)**: Instead of just picking the highest frame per *class* across the whole video, it will use a temporal sliding window. If the predicted pose changes for a sustained period, it saves that distinct segment. This fixes the issue where a 5-pose video only detected 3 (if the user repeated a pose, or the model fluctuated).
  - Displays a loop over all detected poses:
    - Highest relevant frame for that specific pose class.
    - Top 20 features logic.
    - Stick figure comparison (vs that pose's reference) & AI feedback.
  - Shows Physiotherapist's final feedback once provided.
- **Physiotherapist Dashboard**:
  - View requests assigned to them.
  - See 5 FPS extracted frames.
  - Analyzed view showing the loop of all distinct detected poses, relevant frames, stick figures, and feedback.
  - Text area to provide human feedback back to the patient.

### Dependencies
#### [NEW] [requirements.txt](file:///c:/Users/Nani/Downloads/Project/requirements.txt)(file:///c:/Users/Nani/Downloads/Project/requirements.txt)
- `streamlit`, `streamlit-option-menu`, `mediapipe`, `opencv-python`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`

## Verification Plan

### Automated Tests
- Run `python train_model.py` and verify `model.pkl` and `reference_poses.json` are created from the `YogaPoses` folder.
- Test [pose_utils.py](file:///C:/Users/Nani/Downloads/Project/pose_utils.py) by passing a dummy video through [process_video](file:///c:/Users/Nani/Downloads/Project/pose_utils.py#36-88) and guaranteeing exactly 5 FPS extraction and human detection thresholding.

### Manual Verification
1. Open Streamlit app via `streamlit run app.py`.
2. Sign up as Admin, Physio, and Patient.
3. Admin Page: Verify model metrics are correctly read from the training output.
4. Patient Page: Upload an empty video or non-human video -> Verify "Invalid Video" error.
5. Patient Page: Upload a real exercise video. Verify frame extraction, pose label, side-by-side stick figures on black background, and AI feedback.
6. Physio Page: Log in as physio, view the patient's request, check the 5 FPS analyzed frames, and submit feedback.
7. Patient Page: Log back in and confirm physio's feedback is visible.
