import json
import math
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple
from sklearn.ensemble import RandomForestClassifier

DATA_DIR = Path(__file__).parent / "data"

SENTIMENT_MAP = {
    "declining": -1.0,
    "stable": 0.0,
    "improving": 1.0
}

FEATURE_BOUNDS = {
    "deal_size": (20000.0, 1500000.0),
    "days_in_stage": (1.0, 180.0),
    "response_latency_hrs": (0.5, 72.0),
    "stakeholder_count": (1.0, 12.0),
    "competitor_mentions": (0.0, 6.0),
    "scope_change_flags": (0.0, 4.0),
    "sentiment": (-1.0, 1.0)
}

def scale_feature(val: float, bound_key: str) -> float:
    min_v, max_v = FEATURE_BOUNDS[bound_key]
    clamped = max(min_v, min(max_v, float(val)))
    return (clamped - min_v) / (max_v - min_v)

def extract_normalized_features(deal: Dict[str, Any]) -> List[float]:
    """Extracts normalized numerical vector (0.0 - 1.0 scale per feature) for ML classification & k-NN distance."""
    deal_size = float(deal.get("deal_size", 50000.0))
    days = float(deal.get("days_in_stage", 14.0))
    latency = float(deal.get("response_latency_hrs", 12.0))
    stakeholders = float(deal.get("stakeholder_count", 2.0))
    competitors = float(deal.get("competitor_mentions", 0.0))
    scope = float(deal.get("scope_change_flags", 0.0))
    sentiment_val = SENTIMENT_MAP.get(str(deal.get("sentiment_trend", "stable")).lower(), 0.0)

    vec = [
        scale_feature(deal_size, "deal_size"),
        scale_feature(days, "days_in_stage"),
        scale_feature(latency, "response_latency_hrs"),
        scale_feature(stakeholders, "stakeholder_count"),
        scale_feature(competitors, "competitor_mentions"),
        scale_feature(scope, "scope_change_flags"),
        scale_feature(sentiment_val, "sentiment")
    ]
    return vec

def euclidean_distance(v1: List[float], v2: List[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(v1, v2)))

class DealScorer:
    def __init__(self):
        self.historical_deals: List[Dict[str, Any]] = []
        self.historical_vectors: List[Tuple[Dict[str, Any], List[float]]] = []
        self.clf: RandomForestClassifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained: bool = False
        self.load_and_train()

    def load_and_train(self):
        hist_file = DATA_DIR / "historical_deals.json"
        if hist_file.exists():
            with open(hist_file, "r") as f:
                self.historical_deals = json.load(f)

            X_train = []
            y_train = []
            self.historical_vectors = []

            for deal in self.historical_deals:
                vec = extract_normalized_features(deal)
                self.historical_vectors.append((deal, vec))
                X_train.append(vec)
                
                # Target: 1 if deal was stalled or lost (at risk), 0 if won
                outcome = deal.get("outcome", "stalled").lower()
                is_at_risk = 1 if outcome in ["stalled", "lost"] else 0
                y_train.append(is_at_risk)

            if len(X_train) > 0:
                self.clf.fit(X_train, y_train)
                self.is_trained = True

    def score_deal(self, live_deal: Dict[str, Any], k: int = 5) -> Dict[str, Any]:
        """
        Scores a live deal using a Random Forest Classifier trained on 550 historical deals.
        Also retrieves nearest historical analogs via Euclidean nearest-neighbors.
        """
        if not self.is_trained:
            self.load_and_train()

        live_vec = extract_normalized_features(live_deal)

        # 1. Random Forest Classifier Risk Probability
        if self.is_trained:
            # Predict probability of being at-risk (class 1: stalled/lost)
            proba = self.clf.predict_proba([live_vec])[0]
            # Prob class 1
            risk_prob = proba[1] if len(proba) > 1 else proba[0]
            risk_percentage = round(float(risk_prob) * 100, 1)
        else:
            risk_percentage = 50.0

        # 2. k-NN Nearest Historical Analogs Retrieval
        distances = []
        for deal, hist_vec in self.historical_vectors:
            dist = euclidean_distance(live_vec, hist_vec)
            distances.append((dist, deal))

        distances.sort(key=lambda x: x[0])
        nearest_neighbors = distances[:k]

        analogs = []
        for dist, deal in nearest_neighbors:
            analogs.append({
                "deal_id": deal.get("deal_id"),
                "company_name": deal.get("company_name"),
                "deal_size": deal.get("deal_size"),
                "days_in_stage": deal.get("days_in_stage"),
                "outcome": deal.get("outcome", "stalled"),
                "similarity_distance": round(dist, 3)
            })

        if risk_percentage >= 60:
            risk_category = "High Risk"
        elif risk_percentage >= 35:
            risk_category = "Medium Risk"
        else:
            risk_category = "Low Risk"

        return {
            "risk_score": risk_percentage,
            "risk_category": risk_category,
            "nearest_analogs": analogs,
            "model_type": "RandomForestClassifier + k-NN Analogs"
        }

# Singleton instance
scorer = DealScorer()
