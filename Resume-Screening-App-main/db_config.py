# db_config.py
import mysql.connector

def get_db_connection():
    conn = mysql.connector.connect(
        host="localhost",
        user="root",
        password="Thor7008",
        database="resume_db"
    )
    return conn
