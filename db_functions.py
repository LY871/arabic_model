import sqlite3
from pathlib import Path
from typing import Optional
import re
from datetime import datetime
import json

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
DB_PATH = DATA_DIR / "app.db"

def get_db_connection():
    """Create a database connection."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def upgrade_database():
    """Upgrade existing database schema without deleting data."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Check if email column exists in users table
    cursor.execute("PRAGMA table_info(users)")
    columns = cursor.fetchall()
    column_names = [col[1] for col in columns]  # Column names are at index 1
    
    if 'email' not in column_names:
        print("Adding email column to users table...")
        
        cursor.execute("ALTER TABLE users ADD COLUMN email TEXT")
        
        cursor.execute("SELECT id, username FROM users")
        users = cursor.fetchall()
        
        for user in users:
            user_id = user[0]
            username = user[1]
            unique_email = f"{username}@example.com"
            cursor.execute(
                "UPDATE users SET email = ? WHERE id = ?",
                (unique_email, user_id)
            )
        
        print("Email column added to users table!")
    
    if 'created_at' not in column_names:
        print("Adding created_at column to users table...")
        cursor.execute("ALTER TABLE users ADD COLUMN created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP")
    
    cursor.execute("PRAGMA table_info(recordings)")
    recordings_columns = cursor.fetchall()
    recordings_column_names = [col[1] for col in recordings_columns]
    
    required_columns = [
        'id', 'user_id', 'timestamp', 'topic', 'original_text', 
        'corrected_text', 'total_errors', 'word_count', 'char_count',
        'error_rate', 'grammar_errors', 'spelling_errors', 
        'morphology_errors', 'style_improvements', 'errors_detail'
    ]
    
    for col in required_columns:
        if col not in recordings_column_names:
            print(f"Adding missing column '{col}' to recordings table...")
            if col == 'errors_detail':
                cursor.execute(f"ALTER TABLE recordings ADD COLUMN {col} TEXT")
            elif col in ['error_rate', 'char_count']:
                cursor.execute(f"ALTER TABLE recordings ADD COLUMN {col} REAL DEFAULT 0")
            elif col in ['total_errors', 'word_count', 'grammar_errors', 
                        'spelling_errors', 'morphology_errors', 'style_improvements']:
                cursor.execute(f"ALTER TABLE recordings ADD COLUMN {col} INTEGER DEFAULT 0")
            elif col == 'timestamp':
                cursor.execute(f"ALTER TABLE recordings ADD COLUMN {col} TIMESTAMP DEFAULT CURRENT_TIMESTAMP")
            else:
                cursor.execute(f"ALTER TABLE recordings ADD COLUMN {col} TEXT")
    
    conn.commit()
    conn.close()

def init_db():
    """Initialize the database with required tables."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT,
            password TEXT NOT NULL,
            level TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS recordings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            topic TEXT,
            original_text TEXT,
            corrected_text TEXT,
            total_errors INTEGER DEFAULT 0,
            word_count INTEGER DEFAULT 0,
            char_count INTEGER DEFAULT 0,
            error_rate REAL DEFAULT 0,
            grammar_errors INTEGER DEFAULT 0,
            spelling_errors INTEGER DEFAULT 0,
            morphology_errors INTEGER DEFAULT 0,
            style_improvements INTEGER DEFAULT 0,
            errors_detail TEXT,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    conn.commit()
    conn.close()
    print("Database initialized successfully.")

def create_user(username: str, email: str, password: str, level: str) -> bool:
    """Create a new user account."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT id FROM users WHERE LOWER(username) = LOWER(?)", (username,))
        if cursor.fetchone():
            conn.close()
            print(f"Username '{username}' already exists")
            return False
        
        if email and email.strip():
            cursor.execute("SELECT id FROM users WHERE email IS NOT NULL AND LOWER(email) = LOWER(?)", (email,))
            if cursor.fetchone():
                conn.close()
                print(f"Email '{email}' already exists")
                return False
        
        cursor.execute(
            "INSERT INTO users (username, email, password, level, created_at) VALUES (?, ?, ?, ?, datetime('now'))",
            (username, email if email and email.strip() else None, password, level)
        )
        conn.commit()
        conn.close()
        print(f"User '{username}' created successfully")
        return True
    except sqlite3.Error as e:
        print(f"Database error in create_user: {e}")
        return False

def login_user(username: str, password: str) -> Optional[dict]:
    """Log in a user with username and password."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute(
            "SELECT id, username, level FROM users WHERE username = ? AND password = ?",
            (username, password)
        )
        
        user = cursor.fetchone()
        conn.close()
        
        if user:
            return {
                "user_id": user[0],
                "username": user[1],
                "level": user[2]
            }
        return None
    except sqlite3.Error as e:
        print(f"Database error in login_user: {e}")
        return None

def change_password(user_id: int, current_password: str, new_password: str) -> bool:
    """Change user's password."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute(
        "SELECT id FROM users WHERE id = ? AND password = ?",
        (user_id, current_password)
    )
    
    if cursor.fetchone():
        cursor.execute(
            "UPDATE users SET password = ? WHERE id = ?",
            (new_password, user_id)
        )
        conn.commit()
        conn.close()
        return True
    
    conn.close()
    return False

def save_recording(user_id: int, history_entry: dict):
    """Save a recording session to the database."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO recordings (
            user_id, timestamp, topic, original_text, corrected_text,
            total_errors, word_count, char_count, error_rate,
            grammar_errors, spelling_errors, morphology_errors, style_improvements,
            errors_detail
        ) VALUES (?, datetime('now'), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        user_id,
        history_entry.get("topic"),
        history_entry.get("original_text"),
        history_entry.get("corrected_text"),
        history_entry.get("total_errors"),
        history_entry.get("word_count"),
        history_entry.get("char_count"),
        history_entry.get("error_rate"),
        history_entry.get("grammar_errors"),
        history_entry.get("spelling_errors"),
        history_entry.get("morphology_errors"),
        history_entry.get("style_improvements"),
        json.dumps(history_entry.get("errors_detail", []), ensure_ascii=False)
    ))
    
    conn.commit()
    conn.close()

def load_user_history(user_id: int):
    """Load user's recording history."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT 
            timestamp, topic, original_text, corrected_text,
            total_errors, word_count, char_count, error_rate,
            grammar_errors, spelling_errors, morphology_errors, style_improvements,
            errors_detail
        FROM recordings
        WHERE user_id = ?
        ORDER BY timestamp DESC
    ''', (user_id,))
    
    rows = cursor.fetchall()
    conn.close()
    
    history = []
    for row in rows:
        history.append({
            "timestamp": row[0],
            "topic": row[1],
            "original_text": row[2],
            "corrected_text": row[3],
            "total_errors": row[4],
            "word_count": row[5],
            "char_count": row[6],
            "error_rate": row[7],
            "grammar_errors": row[8],
            "spelling_errors": row[9],
            "morphology_errors": row[10],
            "style_improvements": row[11],
            "errors_detail": json.loads(row[12]) if row[12] else []
        })
    
    return history


if not DB_PATH.exists():
    init_db()
else:
    upgrade_database()