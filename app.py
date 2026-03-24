import streamlit as st
import os
import json
import pickle
import cv2
import tempfile
import numpy as np
import threading
import matplotlib.pyplot as plt
from streamlit_option_menu import option_menu

import database as db
from pose_utils import process_video, extract_landmarks, draw_stick_figure_comparison, generate_ai_feedback
import train_model


POSE_BENEFITS = {
    "Downdog": "Strengthens the whole body, improves circulation, and stretches the hamstrings and calves.",
    "Goddess": "Tones the lower body, opens the hips and chest, and strengthens the core.",
    "Plank": "Builds core strength, strengthens the arms, wrists, and shoulders, and improves posture.",
    "Tree": "Improves balance and focus, strengthens the core, ankles, calves, and thighs.",
    "Warrior1": "Strengthens the shoulders, arms, legs, and ankles. Opens the hips and chest.",
    "Warrior2": "Increases stamina, strengthens the legs and ankles, and stretches the groin and chest.",
    "Warrior3": "Improves balance and posture, strengthens the legs, ankles, and back.",
    "Chair": "Strengthens the thighs and ankles, tones the shoulders, buttocks, hips, and back.",
    "Triangle": "Stretches the legs, muscles around the knee, ankle joints, hips, groin, and hamstrings.",
    "Extended Side Angle": "Stretches the groins and spine, opens the chest and shoulders.",
    "Bridge": "Stretches the chest, neck, and spine. Calms the brain and helps alleviate stress.",
    "Half Moon": "Strengthens the abdomen, ankles, thighs, buttocks, and spine.",
    "Mountain": "Improves posture, strengthens thighs, knees, and ankles, and firms the abdomen.",
    "Eagle": "Strengthens and stretches the ankles and calves. Stretches the thighs, hips, shoulders, and upper back."
}

def get_base64_of_bin_file(bin_file):
    import base64
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

# Ensure uploads directory
if not os.path.exists('uploads'):
    os.makedirs('uploads')
if not os.path.exists('frames'):
    os.makedirs('frames')

st.set_page_config(page_title="Physio AI", layout="wide")

# Session State Initialization
if "user" not in st.session_state:
    st.session_state.user = None
if "role" not in st.session_state:
    st.session_state.role = None

# --- AUTHENTICATION ---
def view_auth():
    st.title("Welcome to Home Physiotherapy System")
    
    selected = option_menu(
        menu_title=None,
        options=["Login", "Signup"],
        icons=["box-arrow-in-right", "person-plus"],
        menu_icon="cast",
        default_index=0,
        orientation="horizontal",
    )
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        with st.container(border=True):
            if selected == "Login":
                st.subheader("Login to your account")
                username = st.text_input("Username", key="log_user")
                password = st.text_input("Password", type="password", key="log_pass")
                if st.button("Login"):
                    user = db.authenticate_user(username, password)
                    if user:
                        st.session_state.user = user['id']
                        st.session_state.role = user['role']
                        st.session_state.username = user['username']
                        st.success("Logged in successfully!")
                        st.rerun()
                    else:
                        st.error("Invalid credentials.")
            elif selected == "Signup":
                st.subheader("Create an account")
                username = st.text_input("Username", key="reg_user")
                password = st.text_input("Password", type="password", key="reg_pass")
                role = st.selectbox("Role", ["Patient", "Physiotherapist", "Admin"])
                if st.button("Sign Up"):
                    if db.create_user(username, password, role):
                        st.success("Account created! Please log in.")
                    else:
                        st.error("Username already exists.")

# --- NAVIGATION BAR ---
def navbar():
    st.sidebar.title(f"Hello, {st.session_state.username}")
    st.sidebar.markdown(f"**Role:** {st.session_state.role}")
    if st.sidebar.button("Logout"):
        st.session_state.user = None
        st.session_state.role = None
        st.rerun()

# --- ANALYZE LOGIC ---
def run_analysis(video_path):
    if not os.path.exists(train_model.MODEL_PATH):
        return {"error": "Model not trained yet! Please contact admin."}

    with open(train_model.MODEL_PATH, 'rb') as f:
        rf_clf = pickle.load(f)
    with open(train_model.SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
    with open(train_model.ENCODER_PATH, 'rb') as f:
        le = pickle.load(f)
    with open(train_model.REF_POSES_PATH, 'r') as f:
        ref_poses = json.load(f)
    with open(train_model.METRICS_PATH, 'r') as f:
        metrics = json.load(f)

    try:
        frames_data = process_video(video_path, fps=5)
    except Exception as e:
        return {"error": str(e)}

    # Multi-pose temporal segmentation
    # Instead of just picking the single best frame per class globally,
    # we track segments of time where a pose is consistently confident.
    
    pose_segments = []
    current_segment = None
    
    for i, frame_data in enumerate(frames_data):
        frame = frame_data["frame"]
        timestamp = frame_data["timestamp"]
        lms = extract_landmarks(frame)
        if lms is not None:
            lms_np = np.array([lms])
            lms_scaled = scaler.transform(lms_np)
            probs = rf_clf.predict_proba(lms_scaled)[0]
            max_prob = np.max(probs)
            pred_idx = np.argmax(probs)
            label = le.classes_[pred_idx]
            
            # Threshold to consider a pose valid
            if max_prob > 0.6: 
                if current_segment is None or current_segment['label'] != label:
                    # Save old segment if it existed
                    if current_segment is not None:
                         pose_segments.append(current_segment)
                    
                    # Start new segment
                    current_segment = {
                        'label': label,
                        'best_prob': max_prob,
                        'best_frame': frame,
                        'best_landmarks': lms,
                        'timestamp': timestamp
                    }
                else:
                    # Continue current segment, update best frame if this one is higher confidence
                    if max_prob > current_segment['best_prob']:
                        current_segment['best_prob'] = max_prob
                        current_segment['best_frame'] = frame
                        current_segment['best_landmarks'] = lms
                        current_segment['timestamp'] = timestamp
            else:
                 # If confidence drops too low, we break the segment
                 if current_segment is not None:
                     pose_segments.append(current_segment)
                     current_segment = None

    # Append the last segment if still active when video ends
    if current_segment is not None:
        pose_segments.append(current_segment)

    if not pose_segments:
        return {"error": "Invalid Video: Human not completely visible or identifiable poses found."}

    results_list = []

    for seg in pose_segments:
        best_frame = seg['best_frame']
        best_landmarks = seg['best_landmarks']
        best_prob = seg['best_prob']
        best_label = seg['label']
        best_timestamp = seg.get('timestamp', 0)

        # Determine Correctness based on if confidence exceeds threshold
        is_correct = False
        if best_prob > 0.7:
             is_correct = True

        # Generate Frame Path
        frame_path = tempfile.mktemp(suffix='.jpg', dir='frames')
        cv2.imwrite(frame_path, best_frame)

        # Stick figure & Feedback
        stick_fig_path = ""
        ai_feedback = "Pose is perfect!"
        
        target_ref_label = best_label

        if not is_correct or target_ref_label not in ref_poses:
            ref_lms = ref_poses.get(target_ref_label)
            if ref_lms:
                stick_fig_path = tempfile.mktemp(suffix='_stick.png', dir='frames')
                draw_stick_figure_comparison(best_landmarks, ref_lms, is_correct, stick_fig_path, pose_name=best_label)
                ai_feedback = generate_ai_feedback(best_landmarks, ref_lms, pose_name=best_label)
            else:
                ai_feedback = "Could not find reference pose metrics. Model might need retraining."
        else:
             ref_lms = ref_poses.get(target_ref_label)
             if ref_lms:
                 ai_feedback = generate_ai_feedback(best_landmarks, ref_lms, is_correct=is_correct, pose_name=best_label)

        results_list.append({
            "matched_frame_path": frame_path,
            "pose_label": best_label,
            "is_correct": is_correct,
            "stick_figure_path": stick_fig_path,
            "ai_feedback": ai_feedback,
            "top_features": metrics.get("top_20_features", []),
            "probability": float(best_prob),
            "timestamp": best_timestamp
        })
    
    return {"poses": results_list}


def display_analysis_results(pose_data):
    time_str = f" @ {pose_data.get('timestamp', 0):.1f}s" if 'timestamp' in pose_data else ""
    st.subheader(f"Analysis Results (Pose: {pose_data['pose_label']} - Confidence: {pose_data['probability']:.2f}{time_str})")
    top_features = pose_data.get('top_features', [])

    is_correct = pose_data['is_correct']
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("### AI Feedback")
        if is_correct:
            st.success("Correct Pose! " + str(pose_data['ai_feedback']))
            if pose_data.get('matched_frame_path') and os.path.exists(pose_data['matched_frame_path']):
                st.image(pose_data['matched_frame_path'], caption="Your Recognized Posture", use_container_width=True)
        else:
            st.error("Incorrect Pose. " + str(pose_data['ai_feedback']))
            # Show stick figure comparison or original frame
            stick_fig = pose_data.get('stick_figure_path', "")
            if stick_fig and os.path.exists(stick_fig):
                 st.image(stick_fig, use_container_width=True)
            elif pose_data.get('matched_frame_path') and os.path.exists(pose_data['matched_frame_path']):
                 st.warning("Could not render stick figure, showing best frame instead.")
                 st.image(pose_data['matched_frame_path'], caption="Your Found Frame", use_container_width=True)
                 
    with col2:
        st.write("### Model Deep Dive")
        pose_label = pose_data['pose_label']
        if pose_label in POSE_BENEFITS:
            st.success(f"**Pose Benefits:** {POSE_BENEFITS[pose_label]}")
            
        st.markdown("**Top 20 Features (Random Forest Importances):**")
        if top_features:
            features = [f[0] for f in top_features]
            importances = [f[1] for f in top_features]
            
            fig, ax = plt.subplots(figsize=(6, 8))
            ax.barh(features[::-1], importances[::-1], color='skyblue')
            ax.set_title(f"Top 20 Feature Importance - {pose_label}")
            ax.set_xlabel("Feature Importance Score")
            st.pyplot(fig)
        else:
            st.write("No feature importances available.")


# --- DASHBOARDS ---
def view_admin():
    navbar()
    st.title("Admin Dashboard")
    
    tab1, tab2 = st.tabs(["Users Management", "Model Performance & Training"])
    
    with tab1:
        st.subheader("All Users")
        users = db.get_all_users()
        if users:
            st.table(users)
        else:
            st.write("No users registered yet.")

    with tab2:
        st.subheader("Model Status")
        
        if st.button("Trigger Model Training / Retraining (Runs in background)"):
             with st.spinner("Training model on YogaPoses dataset..."):
                  train_model.train()
                  st.success("Training Complete!")
                  
        if os.path.exists(train_model.METRICS_PATH):
            with open(train_model.METRICS_PATH, 'r') as f:
                metrics = json.load(f)
                
            st.metric("Total Poses in Dataset", metrics.get("dataset_size", 0))
            colA, colB, colC = st.columns(3)
            colA.metric("Random Forest Accuracy", f"{metrics.get('rf_accuracy', 0)*100:.2f}%")
            colB.metric("Logistic Regression Accuracy", f"{metrics.get('logreg_accuracy', 0)*100:.2f}%")
            colC.metric("XGBoost Accuracy", f"{metrics.get('xgb_accuracy', 0)*100:.2f}%")
            
            st.write("### Supported Classes")
            st.write(", ".join(metrics.get("classes", [])))
            
            st.write("### Evaluation Report (Random Forest)")
            report = metrics.get('rf_report', {})
            import pandas as pd
            if report:
                df = pd.DataFrame(report).transpose()
                st.dataframe(df)
        else:
             st.warning("No model trained yet! Please click the button to train.")

def view_patient():
    navbar()
    st.title("Patient Dashboard")
    
    tab1, tab2 = st.tabs(["Submit New Video", "My Results & Feedbacks"])
    
    with tab1:
        st.subheader("Upload an exercise video")
        physios = db.get_users_by_role('Physiotherapist')
        
        if not physios:
             st.warning("No physiotherapists available. Please wait for an Admin to add them.")
        else:
             physio_dict = {p['username']: p['id'] for p in physios}
             selected_physio_name = st.selectbox("Select Physiotherapist", options=list(physio_dict.keys()))
             
             uploaded_file = st.file_uploader("Upload Video", type=["mp4", "mov", "avi"])
             if st.button("Submit & Analyze") and uploaded_file:
                 vid_path = os.path.join("uploads", uploaded_file.name)
                 with open(vid_path, "wb") as f:
                     f.write(uploaded_file.getbuffer())
                     
                 # Save Request
                 req_id = db.create_request(st.session_state.user, physio_dict[selected_physio_name], vid_path)
                 
                 with st.spinner("Processing video and extracting AI insights..."):
                     results = run_analysis(vid_path)
                     
                     if "error" in results:
                         st.error(results["error"])
                         db.update_request_analysis(req_id, json.dumps({"error": results["error"]}))
                     else:
                         db.update_request_analysis(req_id, json.dumps(results))
                         st.success("Analysis Complete! Head to 'My Results & Feedbacks'.")

    with tab2:
        st.subheader("Your Submission History")
        requests = db.get_requests_for_patient(st.session_state.user)
        if not requests:
            st.info("No submissions found.")
        else:
            for req in requests:
                with st.expander(f"Video submitted on {req['created_at']} (Physio: {req['physio_name']}) - Status: {req['status']}"):
                    if req['status'] == 'Pending':
                        st.warning("Video uploaded but not analyzed.")
                    elif req['multi_pose_data']:
                        data = json.loads(req['multi_pose_data'])
                        if "error" in data:
                            st.error(data["error"])
                        else:
                            st.write(f"### Found {len(data['poses'])} Distinct Pose(s)")
                            for pose_data in data['poses']:
                                display_analysis_results(pose_data)
                                st.divider()
                                
                    if req['physio_feedback']:
                        st.write("### Physiotherapist Feedback")
                        st.info(req['physio_feedback'])

def view_physiotherapist():
    navbar()
    st.title("Physiotherapist Dashboard")
    
    st.subheader("Patient Requests")
    requests = db.get_requests_for_physio(st.session_state.user)
    
    if not requests:
        st.info("No patient requests currently.")
    else:
        for req in requests:
             with st.expander(f"Patient: {req['patient_name']} - Date: {req['created_at']} - Status: {req['status']}"):
                 st.video(req['video_path'])
                 if req['multi_pose_data']:
                     data = json.loads(req['multi_pose_data'])
                     if "error" in data:
                         st.error(data["error"])
                     else:
                         st.write(f"### Found {len(data['poses'])} Distinct Pose(s)")
                         for pose_data in data['poses']:
                             display_analysis_results(pose_data)
                             st.divider()
                 
                 if req['status'] != 'Completed':
                     with st.form(key=f"feedback_form_{req['id']}"):
                         feedback_text = st.text_area("Write your manual feedback for the patient here:")
                         submit = st.form_submit_button("Submit Feedback")
                         if submit:
                             db.update_request_physio_feedback(req['id'], feedback_text)
                             st.success("Feedback submitted!")
                             st.rerun()

# --- MAIN ROUTER ---
if st.session_state.role == "Admin":
    view_admin()
elif st.session_state.role == "Patient":
    view_patient()
elif st.session_state.role == "Physiotherapist":
    view_physiotherapist()
else:
    view_auth()
