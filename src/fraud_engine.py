"""AI Fraud Scoring Engine & Decision Orchestrator (PR-8 Final Version).

Integrates XGBoost + TreeSHAP scoring from PR-6 with the calibrated
Decision Policy, Override rules, entropy-aware confidence, and Circuit Breaker
fallback designed in PR-7.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

FEATURE_COLS: list[str] = [
    "amount",
    "amount_dev_ratio",
    "hour_of_day",
    "is_night",
    "tx_count_10m",
    "tx_count_1h",
    "tx_count_24h",
    "mcc_risk_level",
    "device_trust_status",
    "is_new_recipient",
    "geo_velocity_kmh",
    "recipient_graph_risk",
]

TRIGGER_NAMES: dict[str, str] = {
    "amount": "high_amount",
    "amount_dev_ratio": "amount_dev_anomaly",
    "hour_of_day": "atypical_hour",
    "is_night": "night_time",
    "tx_count_10m": "burst_tx_10m",
    "tx_count_1h": "high_velocity_1h",
    "tx_count_24h": "high_velocity_24h",
    "mcc_risk_level": "high_risk_mcc",
    "device_trust_status": "device_mismatch",
    "is_new_recipient": "new_recipient",
    "geo_velocity_kmh": "anomalous_geo_velocity",
    "recipient_graph_risk": "drop_network_link",
}


def _binary_entropy(prob: float) -> float:
    """Normalized binary entropy in [0.0, 1.0]."""
    p = min(max(prob, 1e-6), 1.0 - 1e-6)
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def compute_model_confidence(fraud_prob: float, missing_count: int) -> float:
    """Combine feature completeness with prediction certainty (PR-7 fix)."""
    completeness = max(0.0, 1.0 - 0.14 * missing_count)
    certainty = 1.0 - 0.15 * _binary_entropy(fraud_prob)
    return round(max(0.15, completeness * certainty), 3)


class DecisionOrchestrator:
    """DP-1 Decision Orchestrator implementing PR-7 calibrated 2D policy."""

    STEP_UP_THRESHOLD = 0.25
    MANUAL_REVIEW_THRESHOLD = 0.70
    HARD_DECLINE_THRESHOLD = 0.95
    GRAPH_OVERRIDE_THRESHOLD = 0.70
    GEO_OVERRIDE_THRESHOLD = 500.0
    CONF_MANUAL_THRESHOLD = 0.80
    CONF_DECLINE_THRESHOLD = 0.85
    CONF_FALLBACK_THRESHOLD = 0.50
    SLA_TIMEOUT_MS = 60.0

    def decide(
        self,
        transaction: dict[str, Any],
        fraud_score: float,
        confidence: float,
        missing_count: int,
        latency_ms: float,
        service_error: bool = False,
    ) -> dict[str, Any]:
        """Route transaction to Auto-Approve, Step-Up 2FA, Manual Review, Hard Decline, or Fallback."""
        if service_error or latency_ms > self.SLA_TIMEOUT_MS or confidence < self.CONF_FALLBACK_THRESHOLD:
            dev_ratio = transaction.get("amount_dev_ratio") or 0.0
            is_night = transaction.get("is_night") or 0
            device_status = transaction.get("device_trust_status") or 0
            rule_triggered = (dev_ratio > 1.3) or (is_night == 1) or (device_status == 2)
            fallback_action = (
                "Manual Review (DP-2, Fallback)"
                if missing_count >= 4
                else ("Step-Up 2FA (Fallback)" if rule_triggered else "Manual Review (DP-2, Fallback)")
            )
            return {
                "dp1_decision": fallback_action,
                "ai_skipped": True,
                "override_reason": "circuit_breaker_or_low_confidence",
            }

        if confidence < self.CONF_MANUAL_THRESHOLD:
            return {
                "dp1_decision": "Manual Review (DP-2)",
                "ai_skipped": False,
                "override_reason": "low_confidence_missing_or_uncertain",
            }

        graph_risk = transaction.get("recipient_graph_risk")
        geo_vel = transaction.get("geo_velocity_kmh")
        is_hard_rule = (
            graph_risk is not None
            and not np.isnan(graph_risk)
            and graph_risk >= 0.90
            and geo_vel is not None
            and not np.isnan(geo_vel)
            and geo_vel > 800.0
        )

        if (fraud_score >= self.HARD_DECLINE_THRESHOLD and confidence >= self.CONF_DECLINE_THRESHOLD) or is_hard_rule:
            return {
                "dp1_decision": "Hard Decline",
                "ai_skipped": False,
                "override_reason": "hard_rule_prefilter" if is_hard_rule and fraud_score < self.HARD_DECLINE_THRESHOLD else None,
            }

        if fraud_score >= self.MANUAL_REVIEW_THRESHOLD:
            return {
                "dp1_decision": "Manual Review (DP-2)",
                "ai_skipped": False,
                "override_reason": None,
            }

        graph_risk = transaction.get("recipient_graph_risk")
        geo_vel = transaction.get("geo_velocity_kmh")
        has_graph_override = graph_risk is not None and not np.isnan(graph_risk) and graph_risk >= self.GRAPH_OVERRIDE_THRESHOLD
        has_geo_override = geo_vel is not None and not np.isnan(geo_vel) and geo_vel > self.GEO_OVERRIDE_THRESHOLD

        if fraud_score >= self.STEP_UP_THRESHOLD or has_graph_override or has_geo_override:
            reason = None
            if fraud_score < self.STEP_UP_THRESHOLD:
                reason = "graph_or_geo_override"
            return {
                "dp1_decision": "Step-Up 2FA",
                "ai_skipped": False,
                "override_reason": reason,
            }

        return {
            "dp1_decision": "Auto-Approve",
            "ai_skipped": False,
            "override_reason": None,
        }


class AIFraudScoringEngine:
    """Real-time fraud scoring engine (XGBoost + TreeSHAP) integrated with DP-1."""

    def __init__(
        self,
        model: xgb.XGBClassifier,
        explainer: shap.TreeExplainer,
        feature_cols: list[str] = FEATURE_COLS,
        orchestrator: DecisionOrchestrator | None = None,
    ) -> None:
        self.model = model
        self.explainer = explainer
        self.feature_cols = feature_cols
        self.orchestrator = orchestrator or DecisionOrchestrator()

    @classmethod
    def train_from_dataframe(cls, df: pd.DataFrame, random_state: int = 42) -> tuple["AIFraudScoringEngine", pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Train XGBoost + TreeSHAP on a 75/25 stratified split."""
        from sklearn.model_selection import train_test_split

        X = df[FEATURE_COLS]
        y = df["is_fraud"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=random_state, stratify=y
        )
        model = xgb.XGBClassifier(
            n_estimators=85,
            max_depth=4,
            learning_rate=0.07,
            subsample=0.80,
            colsample_bytree=0.80,
            eval_metric="logloss",
            random_state=random_state,
        )
        model.fit(X_train, y_train)
        explainer = shap.TreeExplainer(model)
        return cls(model, explainer, FEATURE_COLS), X_train, X_test, y_train, y_test

    def score(self, transaction: dict[str, Any], simulate_error: bool = False) -> dict[str, Any]:
        """Score a single transaction and return JSON-compatible decision payload."""
        t0 = time.perf_counter()

        row: dict[str, float] = {}
        missing_count = 0
        for col in self.feature_cols:
            val = transaction.get(col, np.nan)
            if val is None or (isinstance(val, float) and np.isnan(val)):
                row[col] = np.nan
                missing_count += 1
            else:
                row[col] = float(val)

        X_in = pd.DataFrame([row], columns=self.feature_cols)
        fraud_prob = float(self.model.predict_proba(X_in)[0, 1])
        confidence = compute_model_confidence(fraud_prob, missing_count)

        if fraud_prob < 0.25:
            risk_cat = "Low"
        elif fraud_prob < 0.70:
            risk_cat = "Medium"
        elif fraud_prob < 0.95:
            risk_cat = "High"
        else:
            risk_cat = "Critical"

        shap_vals = self.explainer.shap_values(X_in)
        shap_vec = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0]

        if fraud_prob >= 0.25:
            ranked_idx = np.argsort(shap_vec)[::-1]
        else:
            ranked_idx = np.argsort(np.abs(shap_vec))[::-1]

        top_triggers = [
            TRIGGER_NAMES.get(self.feature_cols[i], self.feature_cols[i])
            for i in ranked_idx[:3]
        ]

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        routing = self.orchestrator.decide(
            transaction=transaction,
            fraud_score=fraud_prob,
            confidence=confidence,
            missing_count=missing_count,
            latency_ms=latency_ms,
            service_error=simulate_error,
        )

        return {
            "transaction_id": transaction.get("transaction_id", "txn_test"),
            "fraud_score": round(fraud_prob, 4),
            "risk_category": risk_cat,
            "model_confidence": confidence,
            "missing_features_count": missing_count,
            "shap_top_triggers": top_triggers,
            "dp1_decision": routing["dp1_decision"],
            "ai_skipped": routing["ai_skipped"],
            "override_reason": routing["override_reason"],
            "latency_ms": latency_ms,
        }
