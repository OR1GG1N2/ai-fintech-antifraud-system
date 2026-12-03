"""Reproducible evaluation & stress-testing script for AI FinTech Anti-Fraud System (PR-8)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from fraud_engine import AIFraudScoringEngine

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "fraud_transactions.csv"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


STRESS_CASES = [
    {
        "id": 1,
        "name": "Типовий денний платіж (Legit)",
        "expected": "Auto-Approve",
        "input": {
            "transaction_id": "txn_01_legit",
            "amount": 450.0, "amount_dev_ratio": 0.85, "hour_of_day": 14, "is_night": 0,
            "tx_count_10m": 1, "tx_count_1h": 1, "tx_count_24h": 3,
            "mcc_risk_level": 0, "device_trust_status": 0, "is_new_recipient": 0,
            "geo_velocity_kmh": 5.0, "recipient_graph_risk": 0.03,
        },
    },
    {
        "id": 2,
        "name": "Помірний ризик (межа ПР-6)",
        "expected": "Step-Up 2FA",
        "input": {
            "transaction_id": "txn_02_stepup",
            "amount": 12500.0, "amount_dev_ratio": 9.5, "hour_of_day": 16, "is_night": 0,
            "tx_count_10m": 2, "tx_count_1h": 4, "tx_count_24h": 8,
            "mcc_risk_level": 1, "device_trust_status": 2, "is_new_recipient": 1,
            "geo_velocity_kmh": 95.0, "recipient_graph_risk": 0.42,
        },
    },
    {
        "id": 3,
        "name": "Сценарій UC-1 (ПР-4/5)",
        "expected": "Step-Up 2FA",
        "input": {
            "transaction_id": "txn_03_uc1",
            "amount": 25000.0, "amount_dev_ratio": 29.4, "hour_of_day": 2, "is_night": 1,
            "tx_count_10m": 1, "tx_count_1h": 3, "tx_count_24h": 6,
            "mcc_risk_level": 1, "device_trust_status": 2, "is_new_recipient": 1,
            "geo_velocity_kmh": 75.0, "recipient_graph_risk": 0.38,
        },
    },
    {
        "id": 4,
        "name": "Критичний фрод",
        "expected": "Hard Decline",
        "input": {
            "transaction_id": "txn_04_critical",
            "amount": 75000.0, "amount_dev_ratio": 45.0, "hour_of_day": 3, "is_night": 1,
            "tx_count_10m": 6, "tx_count_1h": 12, "tx_count_24h": 24,
            "mcc_risk_level": 2, "device_trust_status": 2, "is_new_recipient": 1,
            "geo_velocity_kmh": 880.0, "recipient_graph_risk": 0.97,
        },
    },
    {
        "id": 5,
        "name": "Missing Data (4 пропуски)",
        "expected": "Manual Review (DP-2, Fallback)",
        "input": {
            "transaction_id": "txn_05_missing",
            "amount": 3200.0, "amount_dev_ratio": 2.1, "hour_of_day": 19, "is_night": 0,
            "tx_count_10m": 1, "tx_count_1h": None, "tx_count_24h": None,
            "mcc_risk_level": 0, "device_trust_status": 1, "is_new_recipient": 0,
            "geo_velocity_kmh": None, "recipient_graph_risk": None,
        },
    },
    {
        "id": 6,
        "name": "Нічна атака перебору",
        "expected": "Manual Review (DP-2)",
        "input": {
            "transaction_id": "txn_06_velocity",
            "amount": 18500.0, "amount_dev_ratio": 18.5, "hour_of_day": 4, "is_night": 1,
            "tx_count_10m": 5, "tx_count_1h": 11, "tx_count_24h": 22,
            "mcc_risk_level": 2, "device_trust_status": 2, "is_new_recipient": 1,
            "geo_velocity_kmh": 410.0, "recipient_graph_risk": 0.82,
        },
    },
    {
        "id": 7,
        "name": "Велика легітимна покупка",
        "expected": "Auto-Approve",
        "input": {
            "transaction_id": "txn_07_big_legit",
            "amount": 42000.0, "amount_dev_ratio": 14.0, "hour_of_day": 15, "is_night": 0,
            "tx_count_10m": 1, "tx_count_1h": 1, "tx_count_24h": 2,
            "mcc_risk_level": 0, "device_trust_status": 0, "is_new_recipient": 0,
            "geo_velocity_kmh": 12.0, "recipient_graph_risk": 0.08,
        },
    },
    {
        "id": 8,
        "name": "Поїздка за кордон (авіа)",
        "expected": "Step-Up 2FA",
        "input": {
            "transaction_id": "txn_08_flight",
            "amount": 3500.0, "amount_dev_ratio": 2.0, "hour_of_day": 13, "is_night": 0,
            "tx_count_10m": 1, "tx_count_1h": 2, "tx_count_24h": 4,
            "mcc_risk_level": 0, "device_trust_status": 0, "is_new_recipient": 0,
            "geo_velocity_kmh": 650.0, "recipient_graph_risk": 0.12,
        },
    },
    {
        "id": 9,
        "name": "Соціальна інженерія / дроп",
        "expected": "Step-Up 2FA",
        "input": {
            "transaction_id": "txn_09_soc_eng",
            "amount": 950.0, "amount_dev_ratio": 1.1, "hour_of_day": 19, "is_night": 0,
            "tx_count_10m": 1, "tx_count_1h": 1, "tx_count_24h": 3,
            "mcc_risk_level": 1, "device_trust_status": 2, "is_new_recipient": 1,
            "geo_velocity_kmh": 15.0, "recipient_graph_risk": 0.78,
        },
    },
    {
        "id": 10,
        "name": "Маскування (дроблення сум)",
        "expected": "Step-Up 2FA",
        "input": {
            "transaction_id": "txn_10_smurfing",
            "amount": 1800.0, "amount_dev_ratio": 1.5, "hour_of_day": 1, "is_night": 1,
            "tx_count_10m": 4, "tx_count_1h": 9, "tx_count_24h": 18,
            "mcc_risk_level": 1, "device_trust_status": 0, "is_new_recipient": 1,
            "geo_velocity_kmh": 30.0, "recipient_graph_risk": 0.52,
        },
    },
    {
        "id": 11,
        "name": "Легітимний роумінг (FP #2652)",
        "expected": "Manual Review (DP-2)",
        "input": {
            "transaction_id": "txn_11_fp2652",
            "amount": 2507.0, "amount_dev_ratio": 4.5, "hour_of_day": 3, "is_night": 1,
            "tx_count_10m": 2, "tx_count_1h": 3, "tx_count_24h": 8,
            "mcc_risk_level": 2, "device_trust_status": 1, "is_new_recipient": 1,
            "geo_velocity_kmh": 775.1, "recipient_graph_risk": 0.638,
        },
    },
    {
        "id": 12,
        "name": "Збій Feature Store (6 пропусків)",
        "expected": "Manual Review (DP-2, Fallback)",
        "input": {
            "transaction_id": "txn_12_fs_outage",
            "amount": 15000.0, "amount_dev_ratio": None, "hour_of_day": 14, "is_night": 0,
            "tx_count_10m": None, "tx_count_1h": None, "tx_count_24h": None,
            "mcc_risk_level": 1, "device_trust_status": 1, "is_new_recipient": 1,
            "geo_velocity_kmh": None, "recipient_graph_risk": None,
        },
    },
]


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    engine, _, X_test, _, y_test = AIFraudScoringEngine.train_from_dataframe(df)

    y_probs = engine.model.predict_proba(X_test)[:, 1]
    y_pred = (y_probs >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    # Compare PR-6 vs PR-7/8 decision zone metrics
    legit_mask = y_test.values == 0
    fraud_mask = y_test.values == 1

    pr6_hard_decline_fp = int(((y_probs >= 0.90) & legit_mask).sum())
    pr8_hard_decline_fp = int(((y_probs >= 0.95) & legit_mask).sum())
    pr6_auto_approve_fn = int(((y_probs < 0.30) & fraud_mask).sum())
    pr8_auto_approve_fn = int(((y_probs < 0.25) & fraud_mask).sum())

    n_legit = int(legit_mask.sum())
    pr6_block_fpr = round(pr6_hard_decline_fp / n_legit * 100, 2)
    pr8_block_fpr = round(pr8_hard_decline_fp / n_legit * 100, 2)

    # Latency benchmark
    sample_dicts = X_test.iloc[:50].to_dict(orient="records")
    latencies = [engine.score(d)["latency_ms"] for d in sample_dicts]

    # Run 12 stress cases
    stress_results = []
    passed = 0
    for tc in STRESS_CASES:
        res = engine.score(tc["input"])
        ok = res["dp1_decision"] == tc["expected"]
        if ok:
            passed += 1
        stress_results.append({
            "id": tc["id"],
            "name": tc["name"],
            "expected": tc["expected"],
            "actual": res["dp1_decision"],
            "fraud_score": res["fraud_score"],
            "confidence": res["model_confidence"],
            "ai_skipped": res["ai_skipped"],
            "override_reason": res["override_reason"],
            "latency_ms": res["latency_ms"],
            "passed": ok,
        })

    summary = {
        "dataset_rows": len(df),
        "test_rows": len(X_test),
        "roc_auc": round(float(roc_auc_score(y_test, y_probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_probs)), 4),
        "accuracy_050": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_050": round(float(precision_score(y_test, y_pred)), 4),
        "recall_050": round(float(recall_score(y_test, y_pred)), 4),
        "f1_050": round(float(f1_score(y_test, y_pred)), 4),
        "fpr_050_pct": round(float(fp / (fp + tn) * 100), 2),
        "pr6_hard_decline_fp": pr6_hard_decline_fp,
        "pr6_hard_decline_fpr_pct": pr6_block_fpr,
        "pr8_hard_decline_fp": pr8_hard_decline_fp,
        "pr8_hard_decline_fpr_pct": pr8_block_fpr,
        "pr6_auto_approve_fn": pr6_auto_approve_fn,
        "pr8_auto_approve_fn": pr8_auto_approve_fn,
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "stress_tests_passed": passed,
        "stress_tests_total": len(STRESS_CASES),
        "stress_results": stress_results,
    }

    with open(RESULTS_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Generate comparison chart
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)

    # Left: PR-6 vs PR-8 Hard Decline FPR & Auto-Approve FN
    labels = ["Hard Decline FPR (%)\n(ціль < 0.5%)", "Пропущені фроди\nв Auto-Approve (шт.)"]
    pr6_vals = [pr6_block_fpr, pr6_auto_approve_fn]
    pr8_vals = [pr8_block_fpr, pr8_auto_approve_fn]
    x = np.arange(len(labels))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, pr6_vals, w, label="ПР-6 (пороги 0.30 / 0.90)", color="#94a3b8")
    b2 = axes[0].bar(x + w / 2, pr8_vals, w, label="ПР-8 (пороги 0.25 / 0.95)", color="#1d4ed8")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_title("Ефект калібрування політики DP-1 (Test Set)", fontsize=10, fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].annotate(f"{h}", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")

    # Right: Stress test pass rate PR-6/7 vs PR-8
    st_labels = ["Базова політика (ПР-6/7)", "Фінальна система (ПР-8)"]
    st_vals = [8 / 12 * 100, passed / len(STRESS_CASES) * 100]
    bars = axes[1].bar(st_labels, st_vals, width=0.45, color=["#f59e0b", "#16a34a"])
    axes[1].set_ylim(0, 115)
    axes[1].set_ylabel("Пройдено стрес-тестів (%)", fontsize=9)
    axes[1].set_title("Надійність на 12 стрес- і edge-сценаріях", fontsize=10, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    for bar, raw in zip(bars, ["8/12 (66.7%)", f"{passed}/{len(STRESS_CASES)} ({passed/len(STRESS_CASES)*100:.1f}%)"]):
        axes[1].annotate(raw, xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                         xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "pr8_evaluation_charts.png", dpi=150)
    plt.close(fig)

    print(f"ROC-AUC={summary['roc_auc']} | PR-AUC={summary['pr_auc']} | AvgLatency={summary['avg_latency_ms']}ms")
    print(f"PR-6 Hard Decline FPR={pr6_block_fpr}% ({pr6_hard_decline_fp} FP) -> PR-8={pr8_block_fpr}% ({pr8_hard_decline_fp} FP)")
    print(f"PR-6 Auto-Approve FN={pr6_auto_approve_fn} -> PR-8={pr8_auto_approve_fn}")
    print(f"Stress tests passed: {passed}/{len(STRESS_CASES)}")


if __name__ == "__main__":
    main()
