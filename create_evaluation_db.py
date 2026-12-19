
import sqlite3
from pathlib import Path
import shutil

def create_mini_database(source_db="data/app.db", output_db="data/evaluation_mini.db"):
   
    source_path = Path(source_db)
    if not source_path.exists():
        print(f" Databsse is not exist {source_path}")
        return None
    
    print(f" Extract db from {source_path}")
    
    try:
        source_conn = sqlite3.connect(str(source_path))
        source_cursor = source_conn.cursor()
        
        output_path = Path(output_db)
        
        # if the new db exists, delete it
        if output_path.exists():
            output_path.unlink()
        
        # connect to new db
        output_conn = sqlite3.connect(str(output_path))
        output_cursor = output_conn.cursor()
        
        output_cursor.execute('''
        CREATE TABLE evaluation_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_text TEXT NOT NULL,
            corrected_text TEXT NOT NULL,
            reference_text TEXT,
            source_id INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        ''')
        
        source_cursor.execute("""
        SELECT id, original_text, corrected_text, reference_text
        FROM recordings 
        WHERE original_text IS NOT NULL 
        AND corrected_text IS NOT NULL
        ORDER BY id
        """)
        
        rows = source_cursor.fetchall()
        
        print(f" copying the history... {len(rows)} ")
        
        inserted_count = 0
        for row in rows:
            source_id, original, corrected, reference = row
            
            output_cursor.execute("""
            INSERT INTO evaluation_data 
            (source_id, original_text, corrected_text, reference_text)
            VALUES (?, ?, ?, ?)
            """, (source_id, original, corrected, reference))
            
            inserted_count += 1
        
        output_conn.commit()
        
        source_conn.close()
        output_conn.close()
        
        print(f" New db created {output_path}")
        print(f" Number of rows: {inserted_count}")
        
        return output_path
        
    except Exception as e:
        print(f" Error {e}")
        return None

def verify_mini_database(db_path="data/evaluation_mini.db"):
    
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        
        cursor.execute("PRAGMA table_info(evaluation_data)")
        columns = cursor.fetchall()
        print("\n The structure of evaluation_data:")
        for col in columns:
            print(f"  • {col[1]} ({col[2]})")
        
        cursor.execute("SELECT COUNT(*) FROM evaluation_data")
        count = cursor.fetchone()[0]
        print(f"\n Number of rows: {count}")
        
        
        conn.close()
        
    except Exception as e:
        print(f" Error in verifing: {e}")

if __name__ == "__main__":
    mini_db = create_mini_database()
    
    if mini_db:
        verify_mini_database(str(mini_db))
        
        print(f"\n New db is ready to use")
        print(f" You can open it in SQLite Viewer: {mini_db}")
