"""
csv_handler.py — CSV primary storage
Confidence scores sirf UI mein dikhte hain, CSV mein nahi.
"""

import csv
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

CSV_FILE = os.getenv("CSV_FILE_PATH", "records.csv")

HEADERS = ["id", "sim_number", "plate_no", "imei", "created_at"]


def _next_id() -> int:
    if not os.path.exists(CSV_FILE):
        return 1
    with open(CSV_FILE, "r") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return 1
    return int(rows[-1]["id"]) + 1


def ensure_csv():
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=HEADERS).writeheader()
        print(f"✅ CSV created: {CSV_FILE}")


def append_record(data: dict) -> int:
    ensure_csv()
    record_id = _next_id()
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HEADERS)
        writer.writerow({
            "id":         record_id,
            "sim_number": data.get("sim", ""),
            "plate_no":   data.get("plate", ""),
            "imei":       data.get("imei", ""),
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
    print(f"✅ Saved → id={record_id} | SIM={data.get('sim')} | Plate={data.get('plate')} | IMEI={data.get('imei')}")
    return record_id


def read_all() -> list[dict]:
    ensure_csv()
    with open(CSV_FILE, "r") as f:
        return list(csv.DictReader(f))


def delete_record(record_id) -> bool:
    ensure_csv()
    rows = read_all()

    if record_id is None:
        with open(CSV_FILE, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=HEADERS).writeheader()
        print("🗑 Saare records delete ho gaye")
        return True

    new_rows = [r for r in rows if str(r["id"]) != str(record_id)]
    if len(new_rows) == len(rows):
        return False

    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HEADERS)
        writer.writeheader()
        writer.writerows(new_rows)

    print(f"🗑 Record #{record_id} deleted")
    return True