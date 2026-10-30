"""Generate a realistic fake asset dataset for the NL query engine.

Run from the project root (the folder that contains data/ and engine/):
    python -m data.generate            # 2,000 assets -> data/assets.jsonl
    python -m data.generate --n 5000   # bigger dataset

The seed is fixed, so you get the same assets every run. Dates are relative
to today, so some maintenance/checkout dates are always in the past (overdue).
"""
import argparse
import json
import random
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from faker import Faker

STATES = ["available", "checked_out", "in_maintenance", "retired", "lost"]
DEFAULT_STATE_WEIGHTS = [50, 25, 15, 7, 3]   # % available, checked_out, in_maintenance, retired, lost

# Some groups behave differently: rentals go out a lot, heavy machines are often in the shop
STATE_WEIGHTS_BY_GROUP = {
    "Clothing":          [35, 50, 10, 3, 2],
    "Event Equipment":   [45, 40, 10, 4, 1],
    "Heavy Equipment":   [45, 20, 30, 4, 1],
    "Forklifts":         [50, 15, 30, 4, 1],
    "Vehicles":          [45, 30, 20, 4, 1],
    "Medical Equipment": [60, 15, 20, 4, 1],
}

LOCATIONS = ["Lahore", "Karachi", "Islamabad", "Dubai"]
DEPARTMENTS = ["Engineering", "Finance", "Sales", "HR", "Operations", "Marketing", "Logistics", "Events"]

# How common each group is (relative weights)
GROUP_WEIGHTS = {
    "Laptops": 14, "Monitors": 8, "Phones": 7, "Tablets": 3, "Networking": 3, "Servers": 1,
    "Printers": 3, "Projectors": 2, "Cameras": 3, "Audio": 3,
    "Heavy Equipment": 4, "Forklifts": 5, "Vehicles": 5, "Generators": 2,
    "Tools": 9, "Clothing": 8, "Furniture": 7, "Medical Equipment": 3, "Event Equipment": 4,
}

# (group, manufacturer, model, typical cost in USD)
PRODUCTS = [
    # IT
    ("Laptops", "Dell", "Latitude 5440", 1100),
    ("Laptops", "Apple", "MacBook Pro 14", 2000),
    ("Laptops", "Lenovo", "ThinkPad T14", 1200),
    ("Laptops", "HP", "EliteBook 840", 1150),
    ("Monitors", "Dell", "UltraSharp U2723QE", 600),
    ("Monitors", "LG", "27UL850", 450),
    ("Monitors", "Samsung", "Odyssey G5", 350),
    ("Phones", "Apple", "iPhone 15", 900),
    ("Phones", "Samsung", "Galaxy S24", 850),
    ("Tablets", "Apple", "iPad Air", 650),
    ("Tablets", "Samsung", "Galaxy Tab S9", 700),
    ("Networking", "Cisco", "Catalyst 9200 Switch", 3500),
    ("Networking", "Ubiquiti", "UniFi U6 Pro Access Point", 160),
    ("Servers", "Dell", "PowerEdge R650", 8500),
    ("Printers", "HP", "LaserJet Pro M404", 350),
    ("Printers", "Canon", "imageCLASS MF445", 400),
    # AV and cameras
    ("Projectors", "Epson", "EB-X51", 500),
    ("Cameras", "Canon", "EOS R6 Mark II", 2500),
    ("Cameras", "Sony", "FX3 Cinema Camera", 3900),
    ("Audio", "Shure", "SM58 Microphone", 100),
    ("Audio", "JBL", "EON715 Speaker", 700),
    # Heavy equipment
    ("Heavy Equipment", "Caterpillar", "D6 Bulldozer", 350000),
    ("Heavy Equipment", "Komatsu", "PC210 Excavator", 180000),
    ("Heavy Equipment", "JCB", "3CX Backhoe Loader", 110000),
    ("Heavy Equipment", "Volvo", "L60H Wheel Loader", 160000),
    ("Heavy Equipment", "Bobcat", "S650 Skid Steer Loader", 55000),
    # Forklifts
    ("Forklifts", "Toyota", "8FGU25 Forklift", 32000),
    ("Forklifts", "Hyster", "H50FT Forklift", 30000),
    ("Forklifts", "Linde", "E20 Electric Forklift", 38000),
    ("Forklifts", "Crown", "RR 5700 Reach Truck", 45000),
    # Vehicles
    ("Vehicles", "Toyota", "Corolla", 22000),
    ("Vehicles", "Toyota", "Hilux", 35000),
    ("Vehicles", "Suzuki", "Bolan Van", 9000),
    ("Vehicles", "Honda", "CD 70 Motorcycle", 800),
    # Generators
    ("Generators", "Cummins", "C150 D5 Diesel Generator", 28000),
    ("Generators", "Honda", "EU2200i Portable Generator", 1100),
    # Tools
    ("Tools", "Bosch", "GSB 18V Drill", 150),
    ("Tools", "DeWalt", "DCS570 Circular Saw", 250),
    ("Tools", "Makita", "GA9020 Angle Grinder", 180),
    ("Tools", "Hilti", "TE 30 Rotary Hammer", 900),
    ("Tools", "Fluke", "117 Multimeter", 250),
    ("Tools", "Stanley", "FatMax Tool Kit", 120),
    # Clothing and costumes (rental inventory)
    ("Clothing", "Maria B", "Bridal Lehenga", 1800),
    ("Clothing", "Sana Safinaz", "Embroidered Lehenga", 900),
    ("Clothing", "HSY", "Wedding Sherwani", 1200),
    ("Clothing", "Khaadi", "Silk Saree", 300),
    ("Clothing", "Junaid Jamshed", "Formal Waistcoat", 120),
    ("Clothing", "Elan", "Embroidered Gharara", 1100),
    # Furniture
    ("Furniture", "Herman Miller", "Aeron Chair", 1500),
    ("Furniture", "IKEA", "Bekant Desk", 350),
    ("Furniture", "Steelcase", "Conference Table", 2800),
    ("Furniture", "Interwood", "Filing Cabinet", 250),
    # Medical
    ("Medical Equipment", "Philips", "IntelliVue MX450 Patient Monitor", 9000),
    ("Medical Equipment", "GE", "Vivid T8 Ultrasound", 30000),
    ("Medical Equipment", "Drive Medical", "Wheelchair", 250),
    ("Medical Equipment", "Mindray", "BeneHeart D3 Defibrillator", 7000),
    # Event equipment
    ("Event Equipment", "Eureka", "20x30 Frame Tent", 4500),
    ("Event Equipment", "Lifetime", "6ft Folding Table", 80),
    ("Event Equipment", "Chauvet", "LED Par Stage Light", 300),
]

COLORS = ["Red", "Maroon", "Gold", "Ivory", "Emerald", "Navy", "Pink", "Black", "White", "Silver", "Grey"]


def describe(group, dept, fake):
    """Group-specific description, the words people actually search by."""
    r = random
    if group in ("Laptops", "Tablets"):
        return f"{r.choice([8, 16, 32])}GB RAM, {r.choice(['256GB', '512GB', '1TB'])} SSD. Assigned to the {dept} team."
    if group == "Monitors":
        return f"{r.choice([24, 27, 32])}-inch display used by the {dept} team."
    if group == "Phones":
        return f"Company phone, {r.choice(['128GB', '256GB'])}, issued to the {dept} team."
    if group == "Networking":
        return f"Installed in server room rack {r.randint(1, 8)}, floor {r.randint(1, 5)}."
    if group == "Servers":
        return f"{r.choice([64, 128, 256])}GB RAM, rack {r.randint(1, 8)}. Hosts {r.choice(['ERP', 'file shares', 'backups', 'VMs'])}."
    if group == "Printers":
        return f"Shared printer on floor {r.randint(1, 5)}, {r.choice(['mono', 'colour'])} laser."
    if group in ("Projectors", "Cameras", "Audio"):
        return f"AV kit used for {r.choice(['events', 'client meetings', 'video shoots', 'training sessions'])}."
    if group == "Heavy Equipment":
        return (f"{r.randint(500, 12000):,} engine hours. Diesel. Deployed at "
                f"{r.choice(['Ring Road project', 'DHA Phase 9 site', 'port expansion site', 'quarry site'])}.")
    if group == "Forklifts":
        return (f"Lift capacity {r.choice([1500, 2000, 2500, 3000])} kg, {r.choice(['diesel', 'LPG', 'electric'])}. "
                f"{r.randint(200, 9000):,} operating hours, warehouse {r.choice('ABCD')}.")
    if group == "Vehicles":
        return (f"Registration {fake.bothify('???-####').upper()}, {r.randint(5000, 180000):,} km, "
                f"{r.choice(COLORS).lower()}. Pool vehicle for {dept}.")
    if group == "Generators":
        return f"{r.choice([5, 20, 60, 150])} kVA, {r.randint(100, 6000):,} run hours. Backup power."
    if group == "Tools":
        return f"Kept in tool crib {r.choice('ABC')}{r.randint(1, 20)}. {r.choice(['Cordless', 'Corded', 'Hand tool'])}."
    if group == "Clothing":
        return (f"{r.choice(COLORS)} {r.choice(['silk', 'chiffon', 'velvet', 'net', 'organza'])} with "
                f"{r.choice(['zardozi', 'gota', 'mirror', 'tilla', 'sequin'])} work, size "
                f"{r.choice(['XS', 'S', 'M', 'L', 'XL'])}. Rental item, dry clean only.")
    if group == "Furniture":
        return f"{r.choice(['Black', 'Walnut', 'Oak', 'White', 'Grey'])} finish, floor {r.randint(1, 5)} office."
    if group == "Medical Equipment":
        return f"Located in the {r.choice(['ICU', 'emergency', 'cardiology', 'outpatient'])} ward. Calibration certificate on file."
    if group == "Event Equipment":
        return f"Stored in event warehouse bay {r.randint(1, 30)}. Used for weddings and corporate events."
    return f"Assigned to the {dept} team."


def pick_product():
    groups, weights = zip(*GROUP_WEIGHTS.items())
    group = random.choices(groups, weights=weights)[0]
    return random.choice([p for p in PRODUCTS if p[0] == group])


def make_asset(i, fake, today):
    group, manufacturer, model, base_cost = pick_product()
    state = random.choices(STATES, weights=STATE_WEIGHTS_BY_GROUP.get(group, DEFAULT_STATE_WEIGHTS))[0]
    dept = random.choice(DEPARTMENTS)

    asset = {
        "id": i,
        "account_id": random.choice([1, 2]),          # two accounts to test scoping
        "name": f"{manufacturer} {model}",
        "group": group,
        "manufacturer": manufacturer,
        "model": model,
        "serial": fake.bothify("??##-####").upper(),  # for "lookup" questions
        "location": random.choice(LOCATIONS),
        "state": state,
        "description": describe(group, dept, fake),
        "purchase_date": (today - timedelta(days=random.randint(30, 1500))).isoformat(),
        "cost": round(base_cost * random.uniform(0.8, 1.2), 2),
    }

    # State-specific dates: some overdue, some due today, some in the future
    if state == "in_maintenance":
        asset["maintenance_due_date"] = (today + timedelta(days=random.randint(-20, 20))).isoformat()
    if state == "checked_out":
        asset["checked_out_to"] = fake.name()
        asset["checkout_due_date"] = (today + timedelta(days=random.randint(-15, 30))).isoformat()
    return asset


def print_stats(assets, today):
    """Ground truth you will compare against Elasticsearch and your evals."""
    t = today.isoformat()
    print(f"Wrote {len(assets)} assets to {OUT}")
    print("By state:  ", dict(Counter(a["state"] for a in assets)))
    print("By account:", dict(Counter(a["account_id"] for a in assets)))
    print("By group:  ", dict(Counter(a["group"] for a in assets).most_common()))
    # ISO date strings compare correctly as plain strings
    m_over = sum(1 for a in assets if a.get("maintenance_due_date", "9999") < t)
    c_over = sum(1 for a in assets if a.get("checkout_due_date", "9999") < t)
    print(f"Maintenance overdue (due before {t}): {m_over}")
    print(f"Checkouts overdue   (due before {t}): {c_over}")


OUT = Path(__file__).parent / "assets.jsonl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5000, help="number of assets")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    Faker.seed(args.seed)
    fake = Faker()
    today = date.today()

    assets = [make_asset(i, fake, today) for i in range(1, args.n + 1)]

    # JSON Lines: one asset per line, easy to stream and inspect
    with OUT.open("w") as f:
        for a in assets:
            f.write(json.dumps(a) + "\n")

    print_stats(assets, today)


if __name__ == "__main__":
    main()
