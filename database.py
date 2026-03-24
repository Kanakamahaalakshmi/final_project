import sqlite3
import hashlib
from datetime import datetime
import os

DB_PATH = 'physio.db'

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Create Users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT NOT NULL
        )
    ''')

    # Create Requests table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            physio_id INTEGER NOT NULL,
            video_path TEXT NOT NULL,
            status TEXT DEFAULT 'Pending',
            multi_pose_data TEXT,
            physio_feedback TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (patient_id) REFERENCES users(id),
            FOREIGN KEY (physio_id) REFERENCES users(id)
        )
    ''')
    
    conn.commit()
    conn.close()

def create_user(username, password, role):
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)", 
                       (username, hash_password(password), role))
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        return False

def authenticate_user(username, password):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, role FROM users WHERE username = ? AND password = ?", 
                   (username, hash_password(password)))
    user = cursor.fetchone()
    conn.close()
    if user:
        return {"id": user[0], "username": username, "role": user[1]}
    return None

def get_users_by_role(role):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, username FROM users WHERE role = ?", (role,))
    users = cursor.fetchall()
    conn.close()
    return [{"id": u[0], "username": u[1]} for u in users]

def get_all_users():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, role FROM users")
    users = cursor.fetchall()
    conn.close()
    return [{"id": u[0], "username": u[1], "role": u[2]} for u in users]

def create_request(patient_id, physio_id, video_path):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO requests (patient_id, physio_id, video_path, status)
        VALUES (?, ?, ?, 'Pending')
    ''', (patient_id, physio_id, video_path))
    request_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return request_id

def update_request_analysis(request_id, multi_pose_data_json):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        UPDATE requests 
        SET status = 'Analyzed', multi_pose_data = ?
        WHERE id = ?
    ''', (multi_pose_data_json, request_id))
    conn.commit()
    conn.close()

def update_request_physio_feedback(request_id, physio_feedback):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        UPDATE requests 
        SET status = 'Completed', physio_feedback = ?
        WHERE id = ?
    ''', (physio_feedback, request_id))
    conn.commit()
    conn.close()

def get_requests_for_patient(patient_id):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute('''
        SELECT r.*, u.username as physio_name 
        FROM requests r
        JOIN users u ON r.physio_id = u.id
        WHERE r.patient_id = ?
        ORDER BY r.created_at DESC
    ''', (patient_id,))
    requests = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return requests

def get_requests_for_physio(physio_id):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute('''
        SELECT r.*, u.username as patient_name 
        FROM requests r
        JOIN users u ON r.patient_id = u.id
        WHERE r.physio_id = ?
        ORDER BY r.created_at DESC
    ''', (physio_id,))
    requests = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return requests

# Initialize on import
init_db()
