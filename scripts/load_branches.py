"""Replace the local copy of the clinic branch data (D-10) used by the emergency card (FR-11).

Usage: .venv/Scripts/python -m scripts.load_branches <branches.csv>
CSV columns (header row required): name,address,lat,lon,phone_clinic,phone_igd
The first row is the fallback branch when the user shares no location. The source of truth is the clinic
app's branch master data (Superadmin); rerun this whenever it changes."""
import csv
import sys

from sqlalchemy import delete

from app.db import SessionLocal
from app.models import Branch


def main(path: str) -> None:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [Branch(name=r["name"], address=r.get("address", ""), lat=float(r["lat"]), lon=float(r["lon"]),
                       phone_clinic=r["phone_clinic"], phone_igd=r["phone_igd"]) for r in csv.DictReader(f)]
    with SessionLocal() as db:  # one transaction: a bad file leaves the old data in place
        db.execute(delete(Branch))
        db.add_all(rows)
        db.commit()
    print(f"{len(rows)} branches loaded")


if __name__ == "__main__":
    main(sys.argv[1])
