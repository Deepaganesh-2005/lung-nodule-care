import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash

DB_NAME = "users.db"

def init_db():
    """ Database mariyu Users table ni initialize chestundi """
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            age INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    conn.commit()
    conn.close()
    print("Database & Tables successfully initialized!")

def register_user(name, email, password, age):
    """ Kotha user details ni database lo store chestundi """
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    hashed_password = generate_password_hash(password)
    
    try:
        cursor.execute('''
            INSERT INTO users (name, email, password, age)
            VALUES (?, ?, ?, ?)
        ''', (name, email, hashed_password, age))
        conn.commit()
        conn.close()
        return True, "Registration successful!"
    except sqlite3.IntegrityError:
        conn.close()
        return False, "Email already exists! Please login."
    except Exception as e:
        conn.close()
        return False, f"Error: {str(e)}"

def validate_user(email, password):
    """ Login check kosam user details verify chestundi """
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    cursor.execute('SELECT * FROM users WHERE email = ?', (email,))
    user = cursor.fetchone()
    conn.close()
    
    if user:
        stored_hashed_password = user[3]
        if check_password_hash(stored_hashed_password, password):
            return True, {"id": user[0], "name": user[1], "email": user[2], "age": user[4]}
        else:
            return False, "Incorrect password!"
    else:
        return False, "Email not found! Please register first."

if __name__ == '__main__':
    init_db()