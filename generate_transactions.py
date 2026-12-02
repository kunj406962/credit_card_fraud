#!/usr/bin/env python3
"""
Step 1 of the fraud detection pipeline: generate synthetic card transactions.

Writes two CSV files into an output folder:
    transactions.csv   one row per transaction (legitimate + fraud), in time order
    customers.csv      one row per customer (typical spend, number of devices)

Usage:
    python generate_transactions.py                 # saves to ./data
    python generate_transactions.py --out my_data   # saves to ./my_data
    python generate_transactions.py --legit 100000 --customers 50   # busier accounts

All data is synthetic. With the default settings and seed it is the same data
as the fraud_detection_ct notebook (30,430 rows, 1.41% fraud).
"""
import argparse
import os

import numpy as np
import pandas as pd

DAY = 86_400  # seconds in a day

CATEGORIES = ["grocery", "restaurant", "fuel", "transit", "clothing",
              "electronics", "travel", "gift_cards", "jewelry", "online_services"]

# Purchases are much more likely during the day than at 3 a.m.
HOUR_WEIGHTS = np.array([1, 1, 1, 1, 1, 2, 4, 6, 8, 8, 8, 9,
                         10, 9, 8, 8, 8, 9, 9, 8, 6, 4, 2, 1], dtype=float)
HOUR_WEIGHTS /= HOUR_WEIGHTS.sum()


def make_customers(rng, n):
    return pd.DataFrame({
        "customer_id": np.arange(n),
        "baseline_amount": rng.lognormal(mean=3.4, sigma=0.5, size=n),  # typical spend (~$30)
        "n_devices": rng.integers(1, 4, size=n),                       # registered devices
    })


def gen_legit(rng, customers, n_txn, days):
    """Normal behaviour, with realistic noise so fraud is not trivially separable."""
    cid = rng.choice(customers.customer_id.to_numpy(), size=n_txn)
    base = customers.baseline_amount.to_numpy()[cid]
    n_dev = customers.n_devices.to_numpy()[cid]

    unusual = rng.random(n_txn) < 0.025          # real customers who look suspicious
    k = unusual.sum()                            # (holiday, big one-off purchase, new phone)

    hour = rng.choice(24, size=n_txn, p=HOUR_WEIGHTS)
    night_unusual = unusual & (rng.random(n_txn) < 0.4)
    hour[night_unusual] = rng.integers(0, 6, night_unusual.sum())
    ts = rng.integers(0, days, n_txn) * DAY + hour * 3600 + rng.uniform(0, 3600, n_txn)

    amount = base * rng.lognormal(0, 0.4, n_txn)
    big = rng.random(n_txn) < 0.02               # occasional big purchase
    amount[big] *= rng.uniform(4, 10, big.sum())

    distance = rng.exponential(8, n_txn)
    travel = rng.random(n_txn) < 0.03            # occasional travel
    distance[travel] = rng.uniform(100, 3000, travel.sum())

    category = rng.choice(CATEGORIES, size=n_txn,
                          p=[.25, .20, .12, .10, .10, .05, .04, .04, .02, .08])
    device = cid * 10 + (rng.random(n_txn) * n_dev).astype(int)
    new_dev = rng.random(n_txn) < 0.02           # occasional legitimate new device
    device[new_dev] = cid[new_dev] * 10 + 9

    # the unusual-but-legitimate segment overlaps with fraud on purpose
    distance[unusual] = rng.uniform(100, 4000, k)
    amount[unusual] = base[unusual] * rng.uniform(3, 12, k)
    category[unusual] = rng.choice(["electronics", "jewelry", "travel", "gift_cards"], k)
    nd = unusual & (rng.random(n_txn) < 0.4)
    device[nd] = cid[nd] * 10 + 9

    return pd.DataFrame({"ts": ts, "customer_id": cid, "amount": amount,
                         "distance_km": distance, "category": category,
                         "device_id": device, "is_fraud": 0, "kind": "legit"})


def gen_fraud(rng, customers, n_single, n_bursts, days):
    """Two flavours: single big-ticket fraud (some of it 'stealthy') and rapid bursts."""
    cid = rng.choice(customers.customer_id.to_numpy(), size=n_single)
    base = customers.baseline_amount.to_numpy()[cid]
    stealth = rng.random(n_single) < 0.20        # looks almost normal

    night_hour = np.where(rng.random(n_single) < 0.65, rng.integers(0, 6, n_single),
                          rng.choice(24, size=n_single, p=HOUR_WEIGHTS))
    day_hour = rng.choice(24, size=n_single, p=HOUR_WEIGHTS)
    hour = np.where(stealth, day_hour, night_hour)
    ts = rng.integers(0, days, n_single) * DAY + hour * 3600 + rng.uniform(0, 3600, n_single)

    amount = np.where(stealth, base * rng.lognormal(0, 0.4, n_single),
                      base * rng.uniform(2, 20, n_single))
    distance = np.where(stealth, rng.exponential(8, n_single),
                        rng.uniform(30, 5000, n_single))
    category = np.where(stealth, rng.choice(CATEGORIES[:5], n_single),
                        rng.choice(["electronics", "gift_cards", "jewelry", "travel"], n_single))
    new_dev = rng.random(n_single) < 0.7
    device = np.where(stealth | ~new_dev, cid * 10, cid * 10 + 9)
    single = pd.DataFrame({"ts": ts, "customer_id": cid, "amount": amount,
                           "distance_km": distance, "category": category,
                           "device_id": device, "is_fraud": 1,
                           "kind": np.where(stealth, "stealth", "single")})

    # bursts: 6 small purchases within ~10 minutes on an unknown device
    parts = []
    for _ in range(n_bursts):
        c = int(rng.choice(customers.customer_id.to_numpy()))
        start = rng.integers(0, days) * DAY + rng.uniform(0, DAY - 700)
        k = 6
        parts.append(pd.DataFrame({
            "ts": start + np.sort(rng.uniform(0, 600, k)),
            "customer_id": c,
            "amount": rng.uniform(10, 60, k),
            "distance_km": rng.uniform(50, 3000, k),
            "category": rng.choice(["online_services", "gift_cards"], k),
            "device_id": c * 10 + 9,
            "is_fraud": 1, "kind": "burst"}))
    return pd.concat([single] + parts, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description="Generate synthetic transactions and save them as CSV.")
    p.add_argument("--out", default="data", help="output folder (default: ./data)")
    p.add_argument("--customers", type=int, default=500, help="number of customers (default 500)")
    p.add_argument("--legit", type=int, default=30_000, help="legitimate transactions (default 30000)")
    p.add_argument("--singles", type=int, default=250, help="single fraud transactions (default 250)")
    p.add_argument("--bursts", type=int, default=30, help="fraud bursts of 6 (default 30)")
    p.add_argument("--days", type=int, default=30, help="days of history (default 30)")
    p.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    args = p.parse_args()

    if min(args.customers, args.legit, args.days) < 1 or min(args.singles, args.bursts) < 0:
        p.error("customers, legit and days must be at least 1; singles and bursts cannot be negative")

    rng = np.random.default_rng(args.seed)
    customers = make_customers(rng, args.customers)
    legit = gen_legit(rng, customers, args.legit, args.days)
    fraud = gen_fraud(rng, customers, args.singles, args.bursts, args.days)

    # a stream must be in time order
    df = pd.concat([legit, fraud], ignore_index=True).sort_values("ts").reset_index(drop=True)
    df["ts"] = df.ts.round(3)
    df["amount"] = df.amount.round(2)           # cents
    df["distance_km"] = df.distance_km.round(2)
    customers["baseline_amount"] = customers.baseline_amount.round(2)

    os.makedirs(args.out, exist_ok=True)
    tx_path = os.path.join(args.out, "transactions.csv")
    cu_path = os.path.join(args.out, "customers.csv")
    df.to_csv(tx_path, index=False)
    customers.to_csv(cu_path, index=False)

    print(f"Wrote {len(df):,} transactions ({df.is_fraud.mean():.2%} fraud) to {os.path.abspath(tx_path)}")
    print(f"Wrote {len(customers):,} customers to {os.path.abspath(cu_path)}")
    print(f"Avg history per customer: {len(df) / len(customers):,.0f} transactions")
    print("\nNext step: python fraud_pipeline.py")


if __name__ == "__main__":
    main()
