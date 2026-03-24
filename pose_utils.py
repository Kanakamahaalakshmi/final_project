import cv2
import mediapipe as mp
import numpy as np
import os
import json

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def extract_landmarks(image_path_or_frame):
    if isinstance(image_path_or_frame, str):
        image = cv2.imread(image_path_or_frame)
    else:
        image = image_path_or_frame
        
    if image is None:
        return None

    with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        # Convert the BGR image to RGB before processing.
        results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if not results.pose_landmarks:
            return None
        
        # Flatten landmarks into a 1D array: [x, y, z, v] for 33 landmarks
        landmarks = []
        for lm in results.pose_landmarks.landmark:
            landmarks.extend([lm.x, lm.y, lm.z, lm.visibility])
        return landmarks

def extract_landmarks_with_connections(image):
    with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        return results.pose_landmarks

def process_video(video_path, fps=5):
    """
    Extracts frames at the given FPS.
    Raises ValueError if no human is detected in any of the extracted frames.
    """
    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps == 0 or np.isnan(video_fps):
        video_fps = 30 # fallback
    
    frame_interval = int(video_fps / fps) if video_fps > fps else 1
    
    frames_data = []
    frame_count = 0
    human_detected = False
    
    # Initialize OpenCV HOG for human detection as a secondary check
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    with mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_count % frame_interval == 0:
                # MediaPipe check
                results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                
                # If MP detects something, let's verify with HOG if we haven't found a human yet
                if results.pose_landmarks and not human_detected:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    # HOG detection
                    boxes, weights = hog.detectMultiScale(frame, winStride=(8,8))
                    if len(boxes) > 0:
                        human_detected = True
                    else:
                        # Fallback: if MediaPipe has very high visibility on many joints, trust it anyway
                        visible_joints = sum(1 for lm in results.pose_landmarks.landmark if lm.visibility > 0.7)
                        if visible_joints > 15:
                            human_detected = True

                timestamp_sec = frame_count / video_fps if video_fps > 0 else 0
                frames_data.append({"frame": frame, "timestamp": timestamp_sec})
            frame_count += 1
            
    cap.release()
    
    if not human_detected:
        raise ValueError("Invalid Video: No human detected.")
        
    return frames_data

def is_facing_right(landmarks):
    # Nose (0), Hips (23, 24)
    nose_x = landmarks[0*4]
    
    l_hip_x = landmarks[23*4]
    r_hip_x = landmarks[24*4]
    hip_x = (l_hip_x + r_hip_x) / 2.0
    
    # In MediaPipe, X=0 is the left side of the screen, X=1 is the right side.
    # If the nose is to the right of the hips (nose_x > hip_x), the person is facing right.
    # If the nose is to the left of the hips (nose_x < hip_x), the person is facing left.
    
    # For forward facing poses (like Mountain, Tree), nose_x and hip_x will be very close.
    if abs(nose_x - hip_x) > 0.05:
        return nose_x > hip_x
    
    # Fallback to shoulder calculation to see if they are twisting
    l_shoulder_x = landmarks[11*4]
    r_shoulder_x = landmarks[12*4]
    return l_shoulder_x < r_shoulder_x

def mirror_landmarks(landmarks):
    """ Mirrors the X coordinates of landmarks to flip the skeleton horizontally. """
    mirrored = list(landmarks)
    # MediaPipe poses are 33 landmarks, each with 4 values (x, y, z, v)
    # To mirror horizontally along the center (0.5), new_x = 1.0 - old_x
    for i in range(33):
        base = i * 4
        mirrored[base] = 1.0 - mirrored[base]
        
    # We also need to swap left vs right landmarks so the skeleton structure (e.g. Left Arm -> Right Arm) connects properly
    left_right_pairs = [
        (1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14),
        (15, 16), (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), 
        (27, 28), (29, 30), (31, 32)
    ]
    
    for l_index, r_index in left_right_pairs:
        l_base, r_base = l_index * 4, r_index * 4
        # Swap x, y, z, v
        for offset in range(4):
            mirrored[l_base + offset], mirrored[r_base + offset] = mirrored[r_base + offset], mirrored[l_base + offset]
            
    return mirrored

def draw_skeleton_on_black_canvas(landmarks_list, width=400, height=400):
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    if landmarks_list is None:
        return canvas

    # Convert normalized coordinates back to pixel coordinates
    # We expect a list of 132 elements (33 landmarks * 4 coords)
    pixel_landmarks = {}
    for i in range(33):
        idx = i * 4
        x, y, v = landmarks_list[idx], landmarks_list[idx+1], landmarks_list[idx+3]
        if v > 0.5:  # Only draw visible landmarks
            px = int(x * width)
            py = int(y * height)
            pixel_landmarks[i] = (px, py)
            cv2.circle(canvas, (px, py), 3, (255, 255, 255), -1)

    for connection in mp_pose.POSE_CONNECTIONS:
        start_idx = connection[0]
        end_idx = connection[1]
        
        if start_idx in pixel_landmarks and end_idx in pixel_landmarks:
            cv2.line(canvas, pixel_landmarks[start_idx], pixel_landmarks[end_idx], (255, 255, 255), 2)
            
    return canvas

def draw_stick_figure_comparison(user_landmarks, reference_landmarks, is_correct, output_path, pose_name="Pose"):
    """
    Draws side-by-side comparison. Left: User, Right: Correct Reference.
    Both on black background. Auto-mirrors reference if facing opposite directions.
    """
    
    user_facing_right = is_facing_right(user_landmarks)
    ref_facing_right = is_facing_right(reference_landmarks)
    
    target_reference = reference_landmarks
    if user_facing_right != ref_facing_right:
        # Flip the reference to match the user's orientation
        target_reference = mirror_landmarks(reference_landmarks)
    
    # Create black canvases
    user_canvas = draw_skeleton_on_black_canvas(user_landmarks)
    reference_canvas = draw_skeleton_on_black_canvas(target_reference)
    
    # Add labels below
    # We will expand canvases to add text at the bottom.
    bottom_margin = 50
    user_panel = np.pad(user_canvas, ((0, bottom_margin), (0, 0), (0, 0)), mode='constant', constant_values=255) # white bottom
    ref_panel = np.pad(reference_canvas, ((0, bottom_margin), (0, 0), (0, 0)), mode='constant', constant_values=255)
    
    # Add text
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(user_panel, f"Your {pose_name} Pose", (80, user_canvas.shape[0] + 30), font, 0.7, (100, 100, 100), 2)
    cv2.putText(ref_panel, f"Correct {pose_name} Posture", (80, reference_canvas.shape[0] + 30), font, 0.7, (100, 100, 100), 2)
    
    # Combine side by side
    # Add a white separator in the middle
    separator = np.ones((user_panel.shape[0], 20, 3), dtype=np.uint8) * 255
    combined_image = np.hstack((user_panel, separator, ref_panel))
    
    # Add top margin for title
    top_margin = 60
    final_image = np.pad(combined_image, ((top_margin, 0), (0, 0), (0, 0)), mode='constant', constant_values=255)
    
    # Title
    cv2.putText(final_image, f"Stick Figure Comparison - {pose_name}", (20, 40), font, 1.2, (50, 50, 50), 2)
    
    cv2.imwrite(output_path, final_image)
    return output_path

def generate_ai_feedback(user_landmarks, reference_landmarks, is_correct=False, pose_name=""):
    if is_correct:
        return "Excellent form! Your posture aligns perfectly with the target pose."

    # Mirror reference if needed for distance calculations
    user_facing_right = is_facing_right(user_landmarks)
    ref_facing_right = is_facing_right(reference_landmarks)
    target_reference = mirror_landmarks(reference_landmarks) if user_facing_right != ref_facing_right else reference_landmarks
    
    if user_landmarks is None or target_reference is None:
        return "Could not generate feedback due to missing landmarks."
    
    feedback_lines = []
    
    # Calculate specific directional deviations
    # In MediaPipe: X=0 left, X=1 right. Y=0 top (higher), Y=1 bottom (lower).
    
    # Hips deviation
    user_hip_y = (user_landmarks[23*4 + 1] + user_landmarks[24*4 + 1]) / 2
    ref_hip_y = (target_reference[23*4 + 1] + target_reference[24*4 + 1]) / 2
    
    # Calculate hip difference % (relative to 1.0 being full screen)
    # A difference of 0.1 is roughly 10% of frame height
    if pose_name.lower() in ["plank", "downdog"]:
        if user_hip_y > ref_hip_y + 0.05: # user_hip_y is larger = lower on screen
            diff_pct = int(abs(user_hip_y - ref_hip_y) * 100)
            feedback_lines.append(f"• Raise your hips significantly (~{diff_pct}% too low) to create a proper posture.")
        elif user_hip_y < ref_hip_y - 0.05: # user_hip_y is smaller = higher on screen
            diff_pct = int(abs(user_hip_y - ref_hip_y) * 100)
            if pose_name.lower() == "downdog":
                feedback_lines.append(f"• Press your chest closer to your thighs to improve your V-shape (hips ~{diff_pct}% too high).")
            else:
                feedback_lines.append(f"• Lower your hips significantly (~{diff_pct}% too high) to create a proper line from hips to hands.")
                
    # Arms straightness check (Shoulder vs Elbow vs Wrist Y differences)
    user_arm_y_diff = user_landmarks[15*4+1] - user_landmarks[11*4+1]
    ref_arm_y_diff = target_reference[15*4+1] - target_reference[11*4+1]
    
    if abs(user_arm_y_diff - ref_arm_y_diff) > 0.08:
        feedback_lines.append("• Straighten your arms more and press palms firmly into the ground or extend them fully.")
        
    # Back straightness (Roughly shoulder to hip)
    user_back_y_diff = user_hip_y - (user_landmarks[11*4+1] + user_landmarks[12*4+1])/2
    ref_back_y_diff = ref_hip_y - (target_reference[11*4+1] + target_reference[12*4+1])/2
    
    if abs(user_back_y_diff - ref_back_y_diff) > 0.08:
        feedback_lines.append("• Straighten your back significantly to align your spine with your hips and shoulders.")

    # Knees / Legs check for standing poses
    if pose_name.lower() in ["tree", "warrior1", "warrior2", "triangle", "mountain"]:
        user_knee_y = (user_landmarks[25*4+1] + user_landmarks[26*4+1]) / 2
        ref_knee_y = (target_reference[25*4+1] + target_reference[26*4+1]) / 2
        if abs(user_knee_y - ref_knee_y) > 0.1:
            feedback_lines.append("• Adjust your knee bend; your stance depth does not match the reference pose.")

    # Fallback if no specific rules triggered
    if not feedback_lines:
        key_joints = {
            'Shoulder': 11, 'Elbow': 13, 'Wrist': 15,
            'Hip': 23, 'Knee': 25, 'Ankle': 27
        }
        max_diff = 0
        worst_joint = None
        for name, idx in key_joints.items():
            base = idx * 4
            user_x, user_y = user_landmarks[base], user_landmarks[base+1]
            ref_x, ref_y = target_reference[base], target_reference[base+1]
            diff = np.sqrt((user_x - ref_x)**2 + (user_y - ref_y)**2)
            if diff > max_diff:
                max_diff = diff
                worst_joint = name
        if max_diff > 0.05:
            feedback_lines.append(f"• The most significant deviation is at your {worst_joint} zone. Adjust this area to match the comparison figure.")
        else:
            feedback_lines.append("• You are very close, just minor adjustments are needed across your body.")

    return "\n\n".join(feedback_lines)
