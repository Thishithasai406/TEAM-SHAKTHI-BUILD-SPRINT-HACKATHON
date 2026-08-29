import json
import numpy as np
from pathlib import Path
from deal_scorer import scorer, extract_normalized_features
from recommendation_engine import generate_recovery_recommendation

hist_file = Path('data/historical_deals.json')
live_file = Path('data/live_deals.json')

with open(hist_file, 'r') as f:
    hist_deals = json.load(f)
with open(live_file, 'r') as f:
    live_deals = json.load(f)

print('=== 1. SAMPLE FEATURE VECTORS & NEAREST ANALOGS FOR 5 LIVE DEALS ===')
for i in range(5):
    d = live_deals[i]
    scored = scorer.score_deal(d, k=5)
    live_vec = extract_normalized_features(d)
    print(f"\nLive Deal {i+1} ({d['deal_id']}): {d['company_name']}")
    print(f"  Raw features: size=${d.get('deal_size')}, days={d.get('days_in_stage')}, latency={d.get('response_latency_hrs')}h, sentiment={d.get('sentiment_trend')}, stakeholders={d.get('stakeholder_count')}, comps={d.get('competitor_mentions')}, scope={d.get('scope_change_flags')}")
    print(f"  Normalized Vector: {[round(x, 3) for x in live_vec]}")
    print(f"  Risk Score: {scored['risk_score']}%, Category: {scored['risk_category']}")
    print('  Top 5 Nearest Analogs:')
    for a in scored['nearest_analogs']:
        print(f"    - {a['deal_id']} ({a['company_name']}): size=${a['deal_size']}, days={a['days_in_stage']}, outcome={a['outcome']}, dist={a['similarity_distance']}")

print('\n=== 2. COUNT OF LIVE DEALS WITH AT LEAST ONE WON ANALOG IN TOP-5 ===')
won_analog_counts = []
for d in live_deals:
    scored = scorer.score_deal(d, k=5)
    won_count = sum(1 for a in scored['nearest_analogs'] if a['outcome'] == 'won')
    won_analog_counts.append(won_count)

has_at_least_one_won = sum(1 for c in won_analog_counts if c > 0)
print(f'Live deals with >=1 WON analog in top-5: {has_at_least_one_won} / {len(live_deals)}')
print(f'Distribution of WON analogs per deal in top-5: 0 WONs: {won_analog_counts.count(0)}, 1 WON: {won_analog_counts.count(1)}, 2 WONs: {won_analog_counts.count(2)}, 3 WONs: {won_analog_counts.count(3)}, 4 WONs: {won_analog_counts.count(4)}, 5 WONs: {won_analog_counts.count(5)}')

print('\n=== 3. FEATURE DISTRIBUTION COMPARISON (HISTORICAL VS LIVE) ===')
fields = ['deal_size', 'days_in_stage', 'response_latency_hrs', 'stakeholder_count', 'competitor_mentions', 'scope_change_flags']

for f in fields:
    h_vals = [float(d.get(f, 0)) for d in hist_deals]
    l_vals = [float(d.get(f, 0)) for d in live_deals]
    h_mean, h_std = np.mean(h_vals), np.std(h_vals)
    l_mean, l_std = np.mean(l_vals), np.std(l_vals)
    print(f"Field: {f:20s} | Hist Mean (Std): {h_mean:8.1f} ({h_std:6.1f}) | Live Mean (Std): {l_mean:8.1f} ({l_std:6.1f}) | Hist Range: [{min(h_vals):.1f}, {max(h_vals):.1f}] | Live Range: [{min(l_vals):.1f}, {max(l_vals):.1f}]")

h_sent = [d.get('sentiment_trend') for d in hist_deals]
l_sent = [d.get('sentiment_trend') for d in live_deals]
print('\nSentiment Trend Counts:')
print(f"Historical: declining={h_sent.count('declining')}, stable={h_sent.count('stable')}, improving={h_sent.count('improving')}")
print(f"Live      : declining={l_sent.count('declining')}, stable={l_sent.count('stable')}, improving={l_sent.count('improving')}")

h_outcomes = [d.get('outcome') for d in hist_deals]
print(f"\nHistorical Outcome Counts: won={h_outcomes.count('won')}, lost={h_outcomes.count('lost')}, stalled={h_outcomes.count('stalled')}")
