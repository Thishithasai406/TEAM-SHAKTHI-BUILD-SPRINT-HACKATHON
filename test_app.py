import unittest
import os
import json
from pathlib import Path
from fastapi.testclient import TestClient
from main import app
from feature_extractor import extract_engagement_features, analyze_text_nlp
from deal_scorer import scorer
from recommendation_engine import generate_recovery_recommendation

class TestDealIQExtendedChecks(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_1_data_leakage_prevention(self):
        """Confirm the Random Forest model was trained ONLY on historical set and NEVER saw live set outcomes."""
        hist_path = Path(__file__).parent / "data" / "historical_deals.json"
        live_path = Path(__file__).parent / "data" / "live_deals.json"
        
        with open(hist_path, "r") as f:
            hist_deals = json.load(f)
        with open(live_path, "r") as f:
            live_deals = json.load(f)

        # Confirm scorer training set size equals historical set size
        self.assertEqual(len(scorer.historical_deals), len(hist_deals))
        self.assertEqual(len(scorer.historical_vectors), 550)

        # Confirm all live deals have hidden outcomes ('in_progress')
        for deal in live_deals:
            self.assertEqual(deal.get("outcome"), "in_progress")

        # Confirm no live deal ID exists in the historical training set
        hist_ids = {d["deal_id"] for d in hist_deals}
        live_ids = {d["deal_id"] for d in live_deals}
        intersection = hist_ids.intersection(live_ids)
        self.assertEqual(len(intersection), 0, f"Data leakage detected! Shared IDs: {intersection}")

    def test_2_llm_key_unset_fallback(self):
        """Confirm feature_extractor falls back gracefully to NLP heuristics when OPENAI_API_KEY is unset."""
        original_key = os.environ.get("OPENAI_API_KEY")
        try:
            # Unset API Key
            if "OPENAI_API_KEY" in os.environ:
                del os.environ["OPENAI_API_KEY"]

            raw_deal = {
                "deal_id": "FALLBACK-01",
                "transcript": "Call with Salesforce competitor rep and CTO John. Scope change requested."
            }

            extracted = extract_engagement_features(raw_deal, use_llm=True)
            self.assertEqual(extracted.extractor_used, "heuristic")
            self.assertIn("Salesforce", extracted.competitors_found)
            self.assertGreater(len(extracted.scope_change_phrases), 0)
        finally:
            if original_key:
                os.environ["OPENAI_API_KEY"] = original_key

    def test_3_zero_winning_analogs_recommendation_robustness(self):
        """Confirm recommendation_engine does not crash when nearest analogs contain ZERO 'won' deals."""
        all_lost_analogs = [
            {"deal_id": "DEAL-0001", "outcome": "lost", "deal_size": 100000},
            {"deal_id": "DEAL-0002", "outcome": "stalled", "deal_size": 200000},
            {"deal_id": "DEAL-0003", "outcome": "lost", "deal_size": 150000},
            {"deal_id": "DEAL-0004", "outcome": "stalled", "deal_size": 300000},
            {"deal_id": "DEAL-0005", "outcome": "lost", "deal_size": 250000}
        ]

        raw_deal = {
            "deal_id": "HIGH-RISK-DEAL",
            "deal_size": 500000,
            "competitor_mentions": 3,
            "stakeholder_count": 1,
            "days_in_stage": 95
        }

        rec = generate_recovery_recommendation(raw_deal, risk_score=90.0, nearest_analogs=all_lost_analogs)
        
        self.assertFalse(rec["has_recovered_analogs"])
        self.assertEqual(rec["recovered_analogs_count"], 0)
        self.assertIsNotNone(rec["reason"])
        self.assertIsNotNone(rec["recommendation"])
        self.assertIsNotNone(rec["action_type"])
        self.assertTrue(len(rec["recommendation"]) > 0)

    def test_4_clean_installation_and_app_execution(self):
        """Confirm app runs end-to-end with status code 200 across main endpoints and calculates dollar-value-at-risk."""
        metrics_res = self.client.get("/api/metrics")
        self.assertEqual(metrics_res.status_code, 200)
        metrics_data = metrics_res.json()
        self.assertIn("value_at_risk", metrics_data)
        self.assertGreater(metrics_data["value_at_risk"], 0.0)

        live_res = self.client.get("/api/deals/live")
        self.assertEqual(live_res.status_code, 200)
        live_data = live_res.json()
        self.assertIn("last_refreshed", live_data)
        self.assertIn("deals", live_data)
        self.assertEqual(len(live_data["deals"]), 100)

    def test_5_stage_label_consistency_across_all_six_stages(self):
        """Verify all 6 pipeline stages map accurately without fallback to Evaluation."""
        stages = ["Discovery", "Qualification", "Evaluation", "Proposal", "Negotiation", "Closing"]
        for stg in stages:
            raw_deal = {
                "deal_id": f"TEST-{stg}",
                "company_name": f"{stg} Test Corp",
                "stage": stg,
                "deal_size": 300000,
                "stakeholder_count": 1,
                "competitor_mentions": 3,
                "days_in_stage": 40
            }
            rec = generate_recovery_recommendation(raw_deal, risk_score=85.0, nearest_analogs=[])
            self.assertEqual(rec["stage_category"], stg)
            self.assertTrue(rec["action_type"].startswith(stg), f"Expected action_type to start with '{stg}', got '{rec['action_type']}'")

    def test_6_pipeline_at_risk_metrics_and_deduplication(self):
        """Verify pipeline at risk metrics sum correctly and deduplicate live deals."""
        metrics_res = self.client.get("/api/metrics")
        self.assertEqual(metrics_res.status_code, 200)
        data = metrics_res.json()
        
        self.assertIn("total_pipeline_value", data)
        self.assertIn("value_at_risk", data)
        self.assertIn("high_risk_value", data)
        self.assertIn("medium_risk_value", data)
        self.assertIn("low_risk_value", data)

        # Confirm value_at_risk = high_risk_value + medium_risk_value
        self.assertEqual(data["value_at_risk"], round(data["high_risk_value"] + data["medium_risk_value"], 2))
        # Confirm total_pipeline_value = high + medium + low
        self.assertEqual(data["total_pipeline_value"], round(data["high_risk_value"] + data["medium_risk_value"] + data["low_risk_value"], 2))

        hist_res = self.client.get("/api/deals/historical")
        self.assertEqual(hist_res.status_code, 200)
        self.assertEqual(len(hist_res.json()), 550)

        index_res = self.client.get("/")
        self.assertEqual(index_res.status_code, 200)

    def test_7_outranking_and_root_cause_scenarios(self):
        """Test root-cause ranking, outranking explanations, and positive signal weighting."""
        
        # Scenario 1: High competitor mentions + declining sentiment -> Competitive Pressure
        d1 = {"deal_id": "D1", "competitor_mentions": 4, "sentiment_trend": "declining", "stakeholder_count": 3, "days_in_stage": 15, "response_latency_hrs": 12.0}
        rec1 = generate_recovery_recommendation(d1, risk_score=80.0, nearest_analogs=[])
        self.assertEqual(rec1["root_cause"], "Competitive Pressure")
        why_text1 = " ".join(rec1["why_this_move"]) if isinstance(rec1["why_this_move"], list) else rec1["why_this_move"]
        self.assertIn("Competitive Pressure is the primary root cause", why_text1)

        # Scenario 2: High competitor mentions + healthy sentiment + strong stakeholder coverage -> deprioritize Competitive Pressure if single-threading is present
        d2 = {"deal_id": "D2", "competitor_mentions": 1, "sentiment_trend": "improving", "stakeholder_count": 1, "deal_size": 300000, "days_in_stage": 20, "response_latency_hrs": 10.0}
        rec2 = generate_recovery_recommendation(d2, risk_score=75.0, nearest_analogs=[])
        self.assertEqual(rec2["root_cause"], "Lack of Stakeholder Alignment")

        # Scenario 3: Multiple scope changes + scope-driven delay -> Scope Instability
        d3 = {"deal_id": "D3", "scope_change_flags": 3, "days_in_stage": 55, "stakeholder_count": 4, "response_latency_hrs": 15.0, "competitor_mentions": 0}
        rec3 = generate_recovery_recommendation(d3, risk_score=70.0, nearest_analogs=[])
        self.assertEqual(rec3["root_cause"], "Scope Instability")

        # Scenario 4: Single stakeholder + otherwise healthy communication -> Lack of Stakeholder Alignment
        d4 = {"deal_id": "D4", "stakeholder_count": 1, "deal_size": 250000, "response_latency_hrs": 12.0, "sentiment_trend": "improving", "competitor_mentions": 0}
        rec4 = generate_recovery_recommendation(d4, risk_score=65.0, nearest_analogs=[])
        self.assertEqual(rec4["root_cause"], "Lack of Stakeholder Alignment")

        # Scenario 5: High response latency + declining sentiment -> Buyer Disengagement
        d5 = {"deal_id": "D5", "response_latency_hrs": 55.0, "sentiment_trend": "declining", "stakeholder_count": 4, "competitor_mentions": 0}
        rec5 = generate_recovery_recommendation(d5, risk_score=85.0, nearest_analogs=[])
        self.assertEqual(rec5["root_cause"], "Buyer Disengagement")

        # Scenario 6: Healthy response latency + improving sentiment -> Buyer Disengagement deprioritized
        d6 = {"deal_id": "D6", "response_latency_hrs": 12.0, "sentiment_trend": "improving", "stakeholder_count": 4, "days_in_stage": 75}
        rec6 = generate_recovery_recommendation(d6, risk_score=50.0, nearest_analogs=[])
        self.assertNotEqual(rec6["root_cause"], "Buyer Disengagement")

        # Scenario 7: Procurement evidence -> Procurement Delay
        d7 = {"deal_id": "D7", "stage": "Negotiation", "days_in_stage": 35, "response_latency_hrs": 35.0, "stakeholder_count": 4, "competitor_mentions": 0}
        rec7 = generate_recovery_recommendation(d7, risk_score=75.0, nearest_analogs=[])
        self.assertEqual(rec7["root_cause"], "Procurement Delay")

        # Scenario 8: Long stage duration alone without root cause signals -> never use Stage Stagnation when underlying cause exists
        d8 = {"deal_id": "D8", "stage": "Proposal", "days_in_stage": 80, "stakeholder_count": 1, "deal_size": 300000, "response_latency_hrs": 15.0}
        rec8 = generate_recovery_recommendation(d8, risk_score=80.0, nearest_analogs=[])
        self.assertEqual(rec8["root_cause"], "Lack of Stakeholder Alignment")

        # Scenario 9 & 10: Multiple competing causes -> explicit outranking explanation and positive signals acknowledged in WHY THIS MOVE
        d9 = {"deal_id": "D9", "stage": "Proposal", "days_in_stage": 82, "response_latency_hrs": 4.7, "sentiment_trend": "declining", "competitor_mentions": 5, "scope_change_flags": 4, "stakeholder_count": 4}
        rec9 = generate_recovery_recommendation(d9, risk_score=95.0, nearest_analogs=[])
        self.assertEqual(rec9["root_cause"], "Competitive Pressure")
        why_text9 = " ".join(rec9["why_this_move"]) if isinstance(rec9["why_this_move"], list) else rec9["why_this_move"]
        self.assertIn("Competing factor:", why_text9)
        self.assertIn("Positive signals considered:", why_text9)

    def test_8_why_this_move_formatting_across_all_causes(self):
        """Verify why_this_move returns a clean structured array across all root causes matching all copy-quality rules."""
        causes_deals = [
            ("Competitive Pressure", {"competitor_mentions": 4, "sentiment_trend": "declining"}),
            ("Scope Instability", {"scope_change_flags": 3, "days_in_stage": 50}),
            ("Lack of Stakeholder Alignment", {"stakeholder_count": 1, "deal_size": 300000}),
            ("Buyer Disengagement", {"response_latency_hrs": 60, "sentiment_trend": "declining"}),
            ("Procurement Delay", {"stage": "Negotiation", "days_in_stage": 35}),
            ("Deal Stagnation", {"stage": "Proposal", "days_in_stage": 90})
        ]

        for cause_name, deal_props in causes_deals:
            d = {"deal_id": f"TEST-{cause_name}", "company_name": "Test Co", "stage": "Proposal", **deal_props}
            rec = generate_recovery_recommendation(d, risk_score=80.0, nearest_analogs=[])
            
            self.assertIsInstance(rec["why_this_move"], list)
            self.assertEqual(len(rec["why_this_move"]), 4, f"Expected exactly 4 items in why_this_move list for {cause_name}")
            
            # Verify clean copy rules for each item
            for bullet in rec["why_this_move"]:
                self.assertIsInstance(bullet, str)
                self.assertGreater(len(bullet.strip()), 0, "Bullet item should not be empty")
                self.assertFalse(bullet.startswith("-"), f"Found raw leading dash in: {bullet}")
                self.assertFalse(bullet.startswith("•"), f"Found raw leading bullet in: {bullet}")
                self.assertFalse(bullet.startswith("*"), f"Found raw leading asterisk in: {bullet}")
                self.assertNotIn("**", bullet, f"Found raw markdown bold in: {bullet}")
                self.assertNotIn("..", bullet, f"Found double periods in: {bullet}")
                self.assertNotIn(".,", bullet, f"Found period-comma typo in: {bullet}")
                self.assertTrue(bullet.endswith("."), f"Bullet should end with a period: {bullet}")
                self.assertFalse(bullet.endswith(".."), f"Bullet should not end with double periods: {bullet}")

            # Verify why_not_wait is separate and not in why_this_move
            self.assertNotIn(rec["why_not_wait"], rec["why_this_move"])

    def test_9_comprehensive_twenty_scenario_validation(self):
        """Test all 20 required root-cause and validation scenarios."""
        # 1. Single-threaded large deal
        rec1 = generate_recovery_recommendation({"deal_id": "T1", "stakeholder_count": 1, "deal_size": 400000}, risk_score=80.0, nearest_analogs=[])
        self.assertEqual(rec1["root_cause"], "Lack of Stakeholder Alignment")

        # 2. Strong multi-threading + slow response
        rec2 = generate_recovery_recommendation({"deal_id": "T2", "stakeholder_count": 5, "response_latency_hrs": 55.0, "sentiment_trend": "declining"}, risk_score=75.0, nearest_analogs=[])
        self.assertEqual(rec2["root_cause"], "Buyer Disengagement")

        # 3. Strong multi-threading + fast response
        rec3 = generate_recovery_recommendation({"deal_id": "T3", "stakeholder_count": 5, "response_latency_hrs": 10.0, "sentiment_trend": "improving"}, risk_score=30.0, nearest_analogs=[])
        self.assertEqual(rec3["root_cause"], "Early Stage Qualification Friction")

        # 4. Competitors + declining sentiment
        rec4 = generate_recovery_recommendation({"deal_id": "T4", "competitor_mentions": 3, "sentiment_trend": "declining", "stakeholder_count": 4}, risk_score=85.0, nearest_analogs=[])
        self.assertEqual(rec4["root_cause"], "Competitive Pressure")

        # 5. Competitors + improving sentiment + strong coverage
        rec5 = generate_recovery_recommendation({"deal_id": "T5", "competitor_mentions": 1, "sentiment_trend": "improving", "stakeholder_count": 4, "response_latency_hrs": 12.0}, risk_score=40.0, nearest_analogs=[])
        self.assertNotEqual(rec5["root_cause"], "Competitive Pressure")

        # 6. Zero competitors
        rec6 = generate_recovery_recommendation({"deal_id": "T6", "competitor_mentions": 0, "stakeholder_count": 1}, risk_score=60.0, nearest_analogs=[])
        self.assertNotEqual(rec6["root_cause"], "Competitive Pressure")

        # 7. One scope change alone
        rec7 = generate_recovery_recommendation({"deal_id": "T7", "scope_change_flags": 1, "days_in_stage": 15, "stakeholder_count": 4, "response_latency_hrs": 12.0}, risk_score=35.0, nearest_analogs=[])
        self.assertNotEqual(rec7["root_cause"], "Scope Instability")

        # 8. Multiple scope changes
        rec8 = generate_recovery_recommendation({"deal_id": "T8", "scope_change_flags": 3, "days_in_stage": 50, "stakeholder_count": 4, "response_latency_hrs": 12.0}, risk_score=75.0, nearest_analogs=[])
        self.assertEqual(rec8["root_cause"], "Scope Instability")

        # 9. Scope changes + competitive pressure
        rec9 = generate_recovery_recommendation({"deal_id": "T9", "scope_change_flags": 3, "competitor_mentions": 4, "sentiment_trend": "declining", "stakeholder_count": 4}, risk_score=90.0, nearest_analogs=[])
        self.assertIn(rec9["root_cause"], ["Competitive Pressure", "Scope Instability"])
        self.assertIsNotNone(rec9["competing_root_cause"])

        # 10. High latency + declining sentiment
        rec10 = generate_recovery_recommendation({"deal_id": "T10", "response_latency_hrs": 60.0, "sentiment_trend": "declining", "stakeholder_count": 4}, risk_score=80.0, nearest_analogs=[])
        self.assertEqual(rec10["root_cause"], "Buyer Disengagement")

        # 11. Fast latency + improving sentiment
        rec11 = generate_recovery_recommendation({"deal_id": "T11", "response_latency_hrs": 8.0, "sentiment_trend": "improving", "stakeholder_count": 4}, risk_score=25.0, nearest_analogs=[])
        self.assertNotEqual(rec11["root_cause"], "Buyer Disengagement")

        # 12. Closing + stage stagnation only
        rec12 = generate_recovery_recommendation({"deal_id": "T12", "stage": "Closing", "days_in_stage": 100, "stakeholder_count": 4, "response_latency_hrs": 12.0}, risk_score=60.0, nearest_analogs=[])
        self.assertNotEqual(rec12["root_cause"], "Procurement Delay")

        # 13. Closing + explicit procurement friction
        rec13 = generate_recovery_recommendation({"deal_id": "T13", "stage": "Closing", "days_in_stage": 35, "response_latency_hrs": 35.0, "stakeholder_count": 4}, risk_score=75.0, nearest_analogs=[])
        self.assertEqual(rec13["root_cause"], "Procurement Delay")

        # 14. Negotiation + procurement friction
        rec14 = generate_recovery_recommendation({"deal_id": "T14", "stage": "Negotiation", "days_in_stage": 30, "response_latency_hrs": 32.0, "stakeholder_count": 4}, risk_score=75.0, nearest_analogs=[])
        self.assertEqual(rec14["root_cause"], "Procurement Delay")

        # 15. Negotiation + no procurement evidence
        rec15 = generate_recovery_recommendation({"deal_id": "T15", "stage": "Negotiation", "days_in_stage": 10, "response_latency_hrs": 12.0, "stakeholder_count": 4}, risk_score=30.0, nearest_analogs=[])
        self.assertNotEqual(rec15["root_cause"], "Procurement Delay")

        # 16. Early stage qualification friction
        rec16 = generate_recovery_recommendation({"deal_id": "T16", "stage": "Discovery", "days_in_stage": 10, "stakeholder_count": 4, "response_latency_hrs": 12.0}, risk_score=20.0, nearest_analogs=[])
        self.assertEqual(rec16["root_cause"], "Early Stage Qualification Friction")

        # 17. Discovery with no qualification evidence
        rec17 = generate_recovery_recommendation({"deal_id": "T17", "stage": "Discovery", "days_in_stage": 5, "stakeholder_count": 3, "response_latency_hrs": 10.0}, risk_score=15.0, nearest_analogs=[])
        self.assertEqual(rec17["root_cause"], "Early Stage Qualification Friction")

        # 18. Multiple competing root causes
        rec18 = generate_recovery_recommendation({"deal_id": "T18", "stage": "Proposal", "days_in_stage": 80, "stakeholder_count": 1, "competitor_mentions": 4, "sentiment_trend": "declining"}, risk_score=95.0, nearest_analogs=[])
        self.assertTrue(len(rec18["competing_root_cause"]) > 0)
        self.assertIn("Competing factor:", " ".join(rec18["why_this_move"]))

        # 19. Positive signals contradicting an apparent root cause
        rec19 = generate_recovery_recommendation({"deal_id": "T19", "stage": "Proposal", "competitor_mentions": 1, "sentiment_trend": "improving", "response_latency_hrs": 8.0, "stakeholder_count": 5}, risk_score=40.0, nearest_analogs=[])
        self.assertIn("Positive signals considered:", " ".join(rec19["why_this_move"]))

        # 20. Confirm stakeholder terminology is always Stakeholders Involved: N
        rec20 = generate_recovery_recommendation({"deal_id": "T20", "stakeholder_count": 1}, risk_score=70.0, nearest_analogs=[])
        for b in rec20["why_this_move"]:
            self.assertNotIn("champions", b.lower())
            self.assertNotIn("economic buyer", b.lower())

    def test_10_evidence_grounding_and_no_hallucinated_claims(self):
        """Verify that generated text never hallucinated unobserved evidence (redlines, technical friction, roles)."""
        # Test deal without explicit redline field
        d_proc = {"deal_id": "PROC-TEST", "stage": "Negotiation", "days_in_stage": 35, "response_latency_hrs": 55.0, "stakeholder_count": 7, "competitor_mentions": 4, "scope_change_flags": 1, "sentiment_trend": "stable"}
        rec_proc = generate_recovery_recommendation(d_proc, risk_score=80.0, nearest_analogs=[])
        
        self.assertEqual(rec_proc["root_cause"], "Procurement Delay")
        
        # Verify no hallucinated redline/legal claims when not present in source data
        why_text = " ".join(rec_proc["why_this_move"])
        self.assertNotIn("redlines are blocking", why_text.lower())
        self.assertIn("response latency", why_text.lower())
        self.assertIn("evidence_trace", rec_proc)

        # Verify no inferred stakeholder roles across generated text
        for text in [rec_proc["primary_action"], rec_proc["secondary_action"]] + rec_proc["why_this_move"]:
            self.assertNotIn("champions", text.lower())
            self.assertNotIn("economic buyer", text.lower())

if __name__ == "__main__":
    unittest.main()
