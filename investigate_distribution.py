import json
import numpy as np
from pathlib import Path
from deal_scorer import scorer, extract_normalized_features

live_file = Path('data/live_deals.json')
with open(live_file, 'r') as f:
    live_deals = json.load(f)

scores = []
exact_100_deals = []

for d in live_deals:
    scored = scorer.score_deal(d, k=5)
    score = scored['risk_score']
    scores.append(score)
    
    live_vec = extract_normalized_features(d)
    proba = scorer.clf.predict_proba([live_vec])[0]
    
    if score == 100.0:
        exact_100_deals.append((d, live_vec, proba))

print("=== RISK SCORE DISTRIBUTION ACROSS 100 LIVE DEALS ===")
print(f"Min Score : {min(scores):.1f}%")
print(f"Max Score : {max(scores):.1f}%")
print(f"Mean Score: {np.mean(scores):.1f}%")
print(f"Median    : {np.median(scores):.1f}%")

print("\n=== COUNT PER 10% BUCKET ===")
buckets = {f"{i*10}-{(i+1)*10}%": 0 for i in range(10)}
for s in scores:
    b_idx = min(int(s // 10), 9)
    buckets[f"{b_idx*10}-{(b_idx+1)*10}%"] += 1

for b, count in buckets.items():
    print(f"{b:<10}: {count} deals")

print(f"\n=== EXACTLY 100.0% RISK DEALS COUNT: {len(exact_100_deals)} ===")

print("\n=== 5 SAMPLE DEALS WITH 100.0% RISK SCORE ===")
for i, (deal, vec, proba) in enumerate(exact_100_deals[:5]):
    print(f"\nDeal {i+1}: {deal['deal_id']} ({deal['company_name']})")
    print(f"  Raw Features: size=${deal.get('deal_size')}, days={deal.get('days_in_stage')}, latency={deal.get('response_latency_hrs')}h, sentiment={deal.get('sentiment_trend')}, stakeholders={deal.get('stakeholder_count')}, comps={deal.get('competitor_mentions')}, scope={deal.get('scope_change_flags')}")
    print(f"  Normalized Feature Vector: {[round(x, 3) for x in vec]}")
    print(f"  Raw predict_proba([won_prob, at_risk_prob]): {proba}")
    print(f"  At-Risk Vote Count: {int(proba[1] * 100)} / 100 trees")
