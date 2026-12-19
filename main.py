"""Federated Learning for Healthcare Privacy — main experiment.

Compares four approaches on the same test set:
  1. Local-only      : each hospital trains alone (private, weaker)
  2. Centralized     : all data pooled (accurate, no privacy) [reference]
  3. Federated       : FedAvg across hospitals (private, accurate)
  4. Federated + DP  : FedAvg with differential privacy noise

Run:  python main.py
Outputs are saved in the results/ folder (metrics JSON, graphs, dashboard).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import FEATURES, make_hospital_data, scale_features
from src.evaluate import metrics
from src.hospital import HospitalClient
from src.model import LogisticModel
from src.server import AggregationServer

ROUNDS = 30
LOCAL_EPOCHS = 5
LEARNING_RATE = 0.15
DP_NOISE = 0.02          # differential privacy noise level
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def run_federated(clients, X_test, y_test, noise_sigma=0.0, seed=7):
    rng = np.random.default_rng(seed)
    server = AggregationServer(len(FEATURES))
    history = []
    for rnd in range(1, ROUNDS + 1):
        updates = [c.train_round(server.w, server.b, LOCAL_EPOCHS,
                                 LEARNING_RATE, noise_sigma, rng)
                   for c in clients]
        server.aggregate(updates)
        model = LogisticModel(len(FEATURES))
        model.set_weights(server.w, server.b)
        m = metrics(y_test, model.predict_proba(X_test))
        history.append({"round": rnd, **{k: m[k] for k in
                        ("accuracy", "precision", "recall", "f1", "loss")}})
        print(f"  Round {rnd:2d} | accuracy {m['accuracy']:.4f} | "
              f"F1 {m['f1']:.4f} | loss {m['loss']:.4f}")
    return server, history


def main():
    os.makedirs(RESULTS, exist_ok=True)
    hospitals, X_test_raw, y_test = make_hospital_data()
    X_test = scale_features(X_test_raw)
    clients = [HospitalClient(h["name"], h["X"], h["y"], i + 1)
               for i, h in enumerate(hospitals)]

    print("Hospitals participating (data stays inside each hospital):")
    for c in clients:
        print(f"  {c.name}: {c.n_samples} patients, "
              f"positive cases {int(c.y.sum())}")

    results = {}

    print("\n[1] Local-only training (each hospital alone)")
    local_scores = []
    for c in clients:
        model = LogisticModel(len(FEATURES))
        model.train(c.X, c.y, epochs=150, lr=LEARNING_RATE)
        m = metrics(y_test, model.predict_proba(X_test))
        local_scores.append(m)
        print(f"  {c.name}: accuracy {m['accuracy']:.4f}")
    results["local_only_average"] = {
        k: round(float(np.mean([s[k] for s in local_scores])), 4)
        for k in ("accuracy", "precision", "recall", "f1", "auc", "loss")}
    results["local_only_per_hospital"] = {
        c.name: {k: s[k] for k in ("accuracy", "precision", "recall", "f1")}
        for c, s in zip(clients, local_scores)}

    print("\n[2] Centralized training (all data pooled - reference only)")
    X_all = np.vstack([c.X for c in clients])
    y_all = np.concatenate([c.y for c in clients])
    model = LogisticModel(len(FEATURES))
    model.train(X_all, y_all, epochs=300, lr=LEARNING_RATE)
    results["centralized"] = metrics(y_test, model.predict_proba(X_test))
    print(f"  Centralized accuracy {results['centralized']['accuracy']:.4f}")

    print(f"\n[3] Federated training with FedAvg ({ROUNDS} rounds)")
    server, history = run_federated(clients, X_test, y_test, noise_sigma=0.0)
    model = LogisticModel(len(FEATURES))
    model.set_weights(server.w, server.b)
    results["federated"] = metrics(y_test, model.predict_proba(X_test))
    results["federated_history"] = history

    print(f"\n[4] Federated + differential privacy (noise sigma={DP_NOISE})")
    server_dp, history_dp = run_federated(clients, X_test, y_test,
                                          noise_sigma=DP_NOISE)
    model = LogisticModel(len(FEATURES))
    model.set_weights(server_dp.w, server_dp.b)
    results["federated_dp"] = metrics(y_test, model.predict_proba(X_test))
    results["federated_dp_history"] = history_dp

    # Per-hospital performance of the final federated model (fairness check)
    model.set_weights(server.w, server.b)
    results["federated_per_hospital"] = {
        c.name: {k: metrics(c.y, model.predict_proba(c.X))[k]
                 for k in ("accuracy", "recall", "f1")}
        for c in clients}

    print("\n===== FINAL COMPARISON (common test set) =====")
    print(f"{'Approach':<28}{'Accuracy':<11}{'Precision':<11}"
          f"{'Recall':<9}{'F1':<9}{'AUC'}")
    for label, key in [("Local-only (average)", "local_only_average"),
                       ("Centralized", "centralized"),
                       ("Federated (FedAvg)", "federated"),
                       ("Federated + DP", "federated_dp")]:
        r = results[key]
        print(f"{label:<28}{r['accuracy']:<11}{r['precision']:<11}"
              f"{r['recall']:<9}{r['f1']:<9}{r['auc']}")

    with open(os.path.join(RESULTS, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    _save_graphs(results)
    _save_dashboard(results, clients)
    print(f"\nSaved: results/results.json, results/*.png, results/dashboard.html")
    print("View dashboard:  python dashboard.py   then open http://localhost:8000")


def _save_graphs(results):
    rounds = [h["round"] for h in results["federated_history"]]
    plt.figure(figsize=(8, 4.6))
    plt.plot(rounds, [h["accuracy"] for h in results["federated_history"]],
             marker="o", ms=3, label="Federated (FedAvg)")
    plt.plot(rounds, [h["accuracy"] for h in results["federated_dp_history"]],
             marker="s", ms=3, label="Federated + differential privacy")
    plt.axhline(results["centralized"]["accuracy"], ls="--", color="grey",
                label="Centralized (reference)")
    plt.axhline(results["local_only_average"]["accuracy"], ls=":",
                color="red", label="Local-only average")
    plt.xlabel("Federated round"); plt.ylabel("Test accuracy")
    plt.title("Accuracy across federated rounds"); plt.grid(alpha=0.3)
    plt.legend(fontsize=8.5); plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "accuracy_curve.png"), dpi=200)
    plt.close()

    labels = ["Local-only", "Centralized", "Federated", "Federated + DP"]
    keys = ["local_only_average", "centralized", "federated", "federated_dp"]
    plt.figure(figsize=(8, 4.6))
    bars = plt.bar(labels, [results[k]["accuracy"] * 100 for k in keys],
                   color=["#b05555", "#888888", "#14707a", "#e0a458"])
    for bar, k in zip(bars, keys):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
                 f"{results[k]['accuracy']*100:.1f}%", ha="center", fontsize=10)
    plt.ylabel("Test accuracy (%)"); plt.ylim(0, 100)
    plt.title("Approach comparison: accuracy vs privacy")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "comparison.png"), dpi=200)
    plt.close()


def _save_dashboard(results, clients):
    def row(label, key, privacy):
        r = results[key]
        return (f"<tr><td>{label}</td><td>{r['accuracy']*100:.2f}%</td>"
                f"<td>{r['precision']:.3f}</td><td>{r['recall']:.3f}</td>"
                f"<td>{r['f1']:.3f}</td><td>{r['auc']:.3f}</td>"
                f"<td>{privacy}</td></tr>")
    hosp_rows = "".join(
        f"<tr><td>{c.name}</td><td>{c.n_samples}</td>"
        f"<td>{results['local_only_per_hospital'][c.name]['accuracy']*100:.2f}%</td>"
        f"<td>{results['federated_per_hospital'][c.name]['accuracy']*100:.2f}%</td></tr>"
        for c in clients)
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Federated Learning for Healthcare Privacy - Dashboard</title>
<style>
body{{font-family:Arial,sans-serif;margin:32px;background:#f4f8f9;color:#17323a}}
h1{{color:#1f3a5f}} table{{border-collapse:collapse;background:#fff;margin:14px 0}}
th,td{{border:1px solid #c9d8dc;padding:8px 14px;text-align:left}}
th{{background:#1f3a5f;color:#fff}} img{{max-width:760px;width:100%;margin:12px 0}}
.card{{background:#fff;border:1px solid #c9d8dc;border-radius:10px;padding:18px;margin:16px 0}}
</style></head><body>
<h1>Federated Learning for Healthcare Privacy</h1>
<p>Minor Project | NRI Institute of Information Science &amp; Technology, Bhopal<br>
Team: Satyam Kumar Ahirwar (0115CS231101), Prashant Rahi (0115CS231072),
Rohit Oad (0115CS231090), Prathvi Bhawsar (0115CS231073)<br>
Guide: Ms. Kavita Varma</p>
<div class="card"><h2>Approach Comparison (common test set)</h2>
<table><tr><th>Approach</th><th>Accuracy</th><th>Precision</th><th>Recall</th>
<th>F1</th><th>AUC</th><th>Privacy</th></tr>
{row("Local-only (average)", "local_only_average", "High")}
{row("Centralized", "centralized", "Low (data pooled)")}
{row("Federated (FedAvg)", "federated", "High")}
{row("Federated + Differential Privacy", "federated_dp", "Very High")}
</table>
<p>Raw patient data never leaves any hospital. Only model updates are shared.</p></div>
<div class="card"><h2>Hospitals</h2>
<table><tr><th>Hospital</th><th>Patients</th><th>Local-only accuracy</th>
<th>Federated model accuracy (on own data)</th></tr>{hosp_rows}</table></div>
<div class="card"><h2>Graphs</h2>
<img src="accuracy_curve.png" alt="Accuracy curve">
<img src="comparison.png" alt="Comparison chart"></div>
</body></html>"""
    with open(os.path.join(RESULTS, "dashboard.html"), "w") as f:
        f.write(html)


if __name__ == "__main__":
    main()
