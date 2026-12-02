#!/usr/bin/env python3
"""
Step 2 of the fraud detection pipeline: read the CSVs and analyse them.

Run it and enter the folder that holds transactions.csv and customers.csv
(the folder written by generate_transactions.py), or pass the folder directly:

    python fraud_pipeline.py
    python fraud_pipeline.py data

What it does
    1. Builds the model features for every transaction TWICE:
         NAIVE      plain lists, re-scanning the customer's whole history every time
         OPTIMIZED  dict + deque + set + running average (what the notebook uses)
       and prints the two runs side by side, after checking that both produce
       exactly the same features.
    2. Explains why a deque is the right structure for the "last hour" window and
       shows how the gap grows as history grows (plain text table, no charts).
    3. Scores the later 30% of transactions with a random forest (trained on the
       earlier 70%) and reports what was approved, stepped up or declined.

Writes analysis_report.txt and scored_transactions.csv back into the same folder.
All data is synthetic, so the accuracy numbers describe this simulation only.
"""
import os
import sys
import time
from collections import deque

import numpy as np
import pandas as pd

VELOCITY_WINDOW = 3_600      # "transactions in the last hour", in seconds
DAY = 86_400
SCORE_MAX = 998              # risk score range 0-998
T_STEP_UP, T_DECLINE = 300, 700
REPEATS = 3                  # each timed run is repeated; the fastest is reported
SEED = 42

CATEGORIES = ["grocery", "restaurant", "fuel", "transit", "clothing",
              "electronics", "travel", "gift_cards", "jewelry", "online_services"]
CATEGORY_CODE = {c: i for i, c in enumerate(CATEGORIES)}
STARTER_CATEGORIES = ("grocery", "restaurant", "fuel")
FEATURE_NAMES = ["amount", "amount_ratio", "hour", "is_night", "distance_km",
                 "velocity_1h", "new_device", "new_category", "category_code"]

REQUIRED_TX = ["ts", "customer_id", "amount", "distance_km", "category", "device_id", "is_fraud"]
REQUIRED_CUST = ["customer_id", "baseline_amount", "n_devices"]

REPORT = []


def out(text=""):
    """Print a line and keep it for analysis_report.txt."""
    print(text)
    REPORT.append(text)


# --------------------------------------------------------------------------
# Input: ask for the folder and load the CSVs
# --------------------------------------------------------------------------
def folder_problem(folder):
    for name in ("transactions.csv", "customers.csv"):
        if not os.path.isfile(os.path.join(folder, name)):
            return f"could not find {name} in {folder}"
    return None


def ask_folder():
    if len(sys.argv) > 1:
        folder = os.path.abspath(os.path.expanduser(sys.argv[1].strip().strip("\"'")))
        problem = folder_problem(folder)
        if problem:
            sys.exit(f"Error: {problem}")
        return folder
    while True:
        raw = input("Enter the folder that contains transactions.csv and customers.csv "
                    "[default: ./data]: ").strip().strip("\"'")
        folder = os.path.abspath(os.path.expanduser(raw or "data"))
        problem = folder_problem(folder)
        if problem is None:
            return folder
        print(f"  -> {problem}. Try again (Ctrl+C to quit).\n")


def load_data(folder):
    tx = pd.read_csv(os.path.join(folder, "transactions.csv"))
    customers = pd.read_csv(os.path.join(folder, "customers.csv"))
    for df, required, name in [(tx, REQUIRED_TX, "transactions.csv"),
                               (customers, REQUIRED_CUST, "customers.csv")]:
        missing = [c for c in required if c not in df.columns]
        if missing:
            sys.exit(f"Error: {name} is missing column(s): {', '.join(missing)}")
    unknown = set(tx.customer_id) - set(customers.customer_id)
    if unknown:
        sys.exit(f"Error: {len(unknown)} customer id(s) in transactions.csv are not in customers.csv")
    if len(tx) < 100:
        sys.exit("Error: need at least 100 transactions to run the analysis")
    tx = tx.sort_values("ts", kind="stable").reset_index(drop=True)   # a stream is in time order
    return tx, customers


# --------------------------------------------------------------------------
# NAIVE approach: everything is a plain list, history is re-scanned every time
# --------------------------------------------------------------------------
class NaiveProfile:
    def __init__(self, cid, baseline, devices):
        self.cid = cid
        self.amounts = [baseline]                        # average = sum(list) / len(list)
        self.timestamps = []                             # velocity = scan the whole list
        self.known_devices = list(devices)               # membership = scan a list
        self.known_categories = list(STARTER_CATEGORIES)


def features_naive(d, customers):
    profiles = [NaiveProfile(int(r.customer_id), r.baseline_amount,
                             [int(r.customer_id) * 10 + k for k in range(int(r.n_devices))])
                for r in customers.itertuples()]
    X = np.empty((len(d["ts"]), len(FEATURE_NAMES)))
    touched = 0                                          # history entries examined
    for i, (ts, cid, amt, dist, cat, dev) in enumerate(
            zip(d["ts"], d["cid"], d["amount"], d["dist"], d["cat"], d["dev"])):
        prof = None
        for p in profiles:                               # find the profile: scan the list
            touched += 1
            if p.cid == cid:
                prof = p
                break
        touched += len(prof.amounts) + len(prof.timestamps)
        avg = sum(prof.amounts) / len(prof.amounts)
        velocity = sum(1 for t in prof.timestamps if ts - t <= VELOCITY_WINDOW)
        hour = int((ts % DAY) // 3600)
        X[i] = [amt, amt / avg, hour, int(hour < 6), dist, velocity,
                int(dev not in prof.known_devices), int(cat not in prof.known_categories),
                CATEGORY_CODE.get(cat, -1)]
        prof.amounts.append(amt)
        prof.timestamps.append(ts)
        if cat not in prof.known_categories:
            prof.known_categories.append(cat)
    return X, touched


# --------------------------------------------------------------------------
# OPTIMIZED approach: dict + deque + set + running average
# --------------------------------------------------------------------------
class FastProfile:
    __slots__ = ("count", "total", "recent", "known_devices", "known_categories")

    def __init__(self, baseline, devices):
        self.count = 1
        self.total = baseline                            # running total: average in O(1)
        self.recent = deque()                            # only the last hour of timestamps
        self.known_devices = set(devices)                # set membership in O(1)
        self.known_categories = set(STARTER_CATEGORIES)


def features_fast(d, customers):
    profiles = {int(r.customer_id): FastProfile(r.baseline_amount,
                                                [int(r.customer_id) * 10 + k for k in range(int(r.n_devices))])
                for r in customers.itertuples()}         # dict lookup in O(1)
    X = np.empty((len(d["ts"]), len(FEATURE_NAMES)))
    touched = 0
    for i, (ts, cid, amt, dist, cat, dev) in enumerate(
            zip(d["ts"], d["cid"], d["amount"], d["dist"], d["cat"], d["dev"])):
        prof = profiles[cid]
        touched += 1
        recent = prof.recent
        while recent and ts - recent[0] > VELOCITY_WINDOW:
            recent.popleft()                             # expired entries leave from the left in O(1)
            touched += 1
        velocity = len(recent)
        avg = prof.total / prof.count
        hour = int((ts % DAY) // 3600)
        X[i] = [amt, amt / avg, hour, int(hour < 6), dist, velocity,
                int(dev not in prof.known_devices), int(cat not in prof.known_categories),
                CATEGORY_CODE.get(cat, -1)]
        prof.count += 1
        prof.total += amt
        recent.append(ts)
        prof.known_categories.add(cat)
    return X, touched


def best_of(fn, *args):
    best = None
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        result = fn(*args)
        elapsed = time.perf_counter() - t0
        if best is None or elapsed < best[0]:
            best = (elapsed, result)
    return best


# --------------------------------------------------------------------------
# Scaling test: velocity feature only, growing history for one customer
# --------------------------------------------------------------------------
def scaling_rows(sizes=(1000, 2000, 4000, 8000)):
    rng = np.random.default_rng(SEED)
    rows = []
    for n in sizes:
        stamps = np.cumsum(rng.exponential(600, n)).tolist()    # ~10 minutes apart

        t0 = time.perf_counter()
        history, naive_counts = [], []
        for t in stamps:
            naive_counts.append(sum(1 for h in history if t - h <= VELOCITY_WINDOW))
            history.append(t)
        naive_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        window, deque_counts = deque(), []
        for t in stamps:
            while window and t - window[0] > VELOCITY_WINDOW:
                window.popleft()
            deque_counts.append(len(window))
            window.append(t)
        deque_s = time.perf_counter() - t0

        rows.append((n, naive_s, deque_s, naive_counts == deque_counts))
    return rows


# --------------------------------------------------------------------------
# Scoring stage: train on the past, score the future
# --------------------------------------------------------------------------
def scoring_stage(X, y, tx, folder):
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import roc_auc_score
    except ImportError:
        out("scikit-learn is not installed, so this step is skipped (pip install scikit-learn).")
        return
    split = int(len(X) * 0.7)
    if y[:split].sum() == 0 or y[split:].sum() == 0:
        out("Not enough fraud rows on both sides of the time split to train and test a model.")
        return

    rf = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=5,
                                class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
    rf.fit(X[:split], y[:split])
    y_test = y[split:]
    scores = np.round(rf.predict_proba(X[split:])[:, 1] * SCORE_MAX).astype(int)
    decision = np.where(scores >= T_DECLINE, "DECLINE", np.where(scores >= T_STEP_UP, "STEP_UP", "APPROVE"))

    fraud, legit = y_test == 1, y_test == 0
    flagged = decision != "APPROVE"
    caught = int((flagged & fraud).sum())
    precision = caught / max(int(flagged.sum()), 1)

    out(f"Trained on the first {split:,} transactions, scored the last {len(y_test):,} "
        f"({int(fraud.sum())} fraud).")
    out(f"Thresholds: step-up at score >= {T_STEP_UP}, decline at score >= {T_DECLINE} (scale 0-{SCORE_MAX}).")
    out("")
    out(pd.crosstab(pd.Series(np.where(fraud, "actual fraud", "actual legit"), name=""),
                    pd.Series(decision, name="decision")).to_string())
    out("")
    out(f"Fraud caught (step-up or decline): {caught} of {int(fraud.sum())} ({caught / fraud.sum():.1%})")
    out(f"Fraud missed (approved):           {int((~flagged & fraud).sum())}")
    out(f"Legit customers declined:          {int(((decision == 'DECLINE') & legit).sum())}")
    out(f"Legit customers asked to step up:  {int(((decision == 'STEP_UP') & legit).sum())}")
    out(f"Precision of flags:                {precision:.1%}")
    out(f"ROC AUC:                           {roc_auc_score(y_test, scores):.3f}")

    scored = tx.iloc[split:][["ts", "customer_id", "amount", "category", "is_fraud"]].copy()
    scored["risk_score"] = scores
    scored["decision"] = decision
    path = os.path.join(folder, "scored_transactions.csv")
    try:
        scored.to_csv(path, index=False)
        out(f"\nSaved scored transactions to {path}")
    except OSError as e:
        out(f"\nCould not save scored_transactions.csv: {e}")


# --------------------------------------------------------------------------
def main():
    folder = ask_folder()
    tx, customers = load_data(folder)
    n = len(tx)

    out("=" * 72)
    out("FRAUD DETECTION PIPELINE: analysis")
    out("=" * 72)
    out(f"Folder:        {folder}")
    out(f"Transactions:  {n:,} ({tx.is_fraud.mean():.2%} fraud) over "
        f"{(tx.ts.max() - tx.ts.min()) / DAY:.0f} days")
    out(f"Customers:     {len(customers):,} (about {n / len(customers):,.0f} transactions each)")
    out("")

    d = {"ts": tx.ts.tolist(), "cid": tx.customer_id.astype(int).tolist(),
         "amount": tx.amount.tolist(), "dist": tx.distance_km.tolist(),
         "cat": tx.category.tolist(), "dev": tx.device_id.astype(int).tolist()}

    # ---- Step 1: same feature job, two ways
    out("STEP 1: build model features for every transaction, two ways")
    out("-" * 72)
    print(f"Running the naive version (best of {REPEATS}, this is the slow one)...")
    naive_s, (X_naive, naive_touched) = best_of(features_naive, d, customers)
    print(f"Running the optimized version (best of {REPEATS})...\n")
    fast_s, (X_fast, fast_touched) = best_of(features_fast, d, customers)

    same = np.allclose(X_naive, X_fast)
    max_diff = float(np.abs(X_naive - X_fast).max())
    speedup = naive_s / fast_s if fast_s > 0 else float("inf")

    out(f"{'':32}{'NAIVE':>18}{'OPTIMIZED':>18}")
    out(f"{'':32}{'(lists, rescans)':>18}{'(dict/deque/set)':>18}")
    out(f"{'total time':32}{naive_s:>17.3f}s{fast_s:>17.3f}s")
    out(f"{'time per transaction':32}{1e6 * naive_s / n:>16.1f}us{1e6 * fast_s / n:>16.1f}us")
    out(f"{'history entries examined':32}{naive_touched:>18,}{fast_touched:>18,}")
    out(f"{'entries examined per txn':32}{naive_touched / n:>18.1f}{fast_touched / n:>18.1f}")
    out("")
    out(f"Speed-up: the optimized version is {speedup:.1f}x faster "
        f"and examines {naive_touched / max(fast_touched, 1):.1f}x fewer entries.")
    out(f"Same answers? {'YES' if same else 'NO'} (largest difference between the two feature tables: {max_diff:.2e})")
    out("")
    out("What changed, per question the scorer asks:")
    out(f"  {'Question':36}{'Naive':24}{'Optimized'}")
    out(f"  {'Find the customer profile':36}{'scan a list, O(c)':24}{'dict lookup, O(1)'}")
    out(f"  {'Transactions in the last hour?':36}{'rescan history, O(n)':24}{'deque window, O(1)*'}")
    out(f"  {'Average amount so far?':36}{'sum the history, O(n)':24}{'running total, O(1)'}")
    out(f"  {'Known device / category?':36}{'scan a list, O(k)':24}{'set lookup, O(1)'}")
    out("  (c = customers, n = a customer's history, k = items in the list;")
    out("   * amortized: each timestamp is added once and removed once)")
    out("")

    # ---- Step 2: why a deque
    out("STEP 2: why a deque for the 'last hour' count?")
    out("-" * 72)
    out("The count is a sliding window over time-ordered timestamps: new ones are added on")
    out("the right, expired ones fall off the left. A deque does both ends in O(1). The naive")
    out("list re-counts the whole history for every transaction (O(n) each, O(n^2) overall),")
    out("and even a list with pop(0) must shift every remaining element on each removal.")
    out("")
    out("Velocity feature only, one customer, history growing (about 10 minutes apart):")
    out(f"  {'history size':>14}{'naive':>12}{'deque':>12}{'speed-up':>12}{'same counts':>14}")
    for size, n_s, d_s, ok in scaling_rows():
        out(f"  {size:>14,}{n_s:>11.3f}s{d_s:>11.4f}s{n_s / d_s:>11.0f}x{'yes' if ok else 'NO':>14}")
    out("As the history doubles, the naive time typically grows about 4x (quadratic) and the deque time about 2x (linear).")
    out("")

    # ---- Step 3: score
    out("STEP 3: score transactions with the optimized features")
    out("-" * 72)
    scoring_stage(X_fast, tx.is_fraud.to_numpy().astype(int), tx, folder)
    out("")
    out("Note: all data is synthetic; accuracy numbers describe this simulation only.")

    report_path = os.path.join(folder, "analysis_report.txt")
    try:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(REPORT) + "\n")
        print(f"\nReport saved to {report_path}")
    except OSError as e:
        print(f"\nCould not save the report: {e}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nCancelled.")
