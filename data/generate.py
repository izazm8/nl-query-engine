from datetime import date, timedelta
import random, json
from faker import Faker
fake = Faker()
STATES = ["available", "checked_out", "in_maintenance", "retired", "lost"]

def make_asset(i):
    state = random.choices(STATES, weights=[50, 25, 15, 7, 3])[0]
    today = date.today()
    a = {"id": i, "account_id": random.choice([1, 2]), "state": state,
         "name": f"{random.choice(['Dell', 'HP', 'Lenovo', 'Apple'])} {random.choice(['Laptop', 'Monitor', 'Projector', 'Printer'])}",
         "location": random.choice(["Lahore", "Karachi", "Islamabad", "Dubai"]),
         "description": fake.sentence(), "purchase_date": str(today - timedelta(days=random.randint(30, 1500)))}
    if state == "in_maintenance":
        a["maintenance_due_date"] = str(today + timedelta(days=random.randint(-20, 20)))
    if state == "checked_out":
        a["checkout_due_date"] = str(today + timedelta(days=random.randint(-15, 30)))
    return a