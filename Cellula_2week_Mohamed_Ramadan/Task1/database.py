import csv
import os
from datetime import datetime

DB_FILE = "toxicity_db.csv"

def init_db():
    if not os.path.exists(DB_FILE):
        with open(DB_FILE, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Timestamp", "Input_Text", "Label", "Confidence"])

def save_to_db(text, label, score):
    with open(DB_FILE, mode="a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([datetime.now(), text, label, score])

def load_db():
    if os.path.exists(DB_FILE):
        with open(DB_FILE, mode="r") as file:
            return file.read()
    return "Database empty."
