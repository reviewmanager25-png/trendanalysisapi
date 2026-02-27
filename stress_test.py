"""
Comprehensive Stress Test for Revulog Classification Engine
============================================================

This test suite specifically targets edge cases and scenarios that have 
been reported as problematic, including:
- Multiple peaks being classified as STABLE
- Small business tier issues
- Percentage data (0-100%) edge cases
"""

import numpy as np
import sys
import os

# Read and execute the classification logic from test_classification.py
# This file contains the standalone classification functions
with open('test_classification.py', 'r') as f:
    content = f.read()
    # Find where the test cases start and only execute the logic part
    end_marker = "# ============================================================================="
    sections = content.split(end_marker)
    # Execute just the classification logic (first 8 sections)
    logic_code = end_marker.join(sections[:8])
    exec(logic_code, globals())

def print_result(name, values, result, expected=None):
    """Print detailed classification result."""
    status = "?" if expected is None else ("✅" if result.state.value == expected else "❌")
    print(f"\n{status} {name}")
    print(f"   Data: n={len(values)}, min={np.min(values):.1f}, max={np.max(values):.1f}, mean={np.mean(values):.1f}")
    print(f"   Result: {result.state.value} ({result.confidence})")
    print(f"   Spikes: {result.spike_count}, Period: {result.period_days}")
    if expected and result.state.value != expected:
        print(f"   ⚠️  EXPECTED: {expected}")
    
    # Show key evidence
    ev = result.evidence
    print(f"   Evidence: baseline={ev.get('baseline')}, threshold={ev.get('threshold')}, events={ev.get('spike_events')}")
    if 'spike_lift' in ev:
        print(f"   Spike lift: {ev.get('spike_lift')}")
    if 'note' in ev:
        print(f"   Note: {ev.get('note')}")


def run_stress_tests():
    """Run all stress tests."""
    print("=" * 70)
    print("REVULOG CLASSIFICATION STRESS TEST")
    print("=" * 70)
    
    failures = []
    
    # =========================================================================
    # TEST GROUP 1: Multiple Peaks - Should be RECURRING, not STABLE
    # =========================================================================
    print("\n" + "=" * 70)
    print("TEST GROUP 1: Multiple Peaks Detection")
    print("=" * 70)
    
    # Test 1.1: Clear periodic spikes (like Image 1 - Ambiance)
    # Weekly data with spikes at weeks 1, 2, 9, 12 - should detect pattern
    np.random.seed(111)
    weekly_ambiance = np.array([15, 50, 15, 0, 0, 0, 0, 40, 0, 0, 14, 0])
    result = classify(weekly_ambiance, "MICRO")
    print_result("Weekly data with 4 clear spikes (like Ambiance chart)", weekly_ambiance, result, "RECURRING")
    if result.state.value != "RECURRING":
        failures.append(("1.1 Weekly 4 spikes", "RECURRING", result.state.value))
    
    # Test 1.2: Sparse but clear spikes
    np.random.seed(112)
    sparse_spikes = np.zeros(90)
    sparse_spikes[[10, 25, 40, 55, 70, 85]] = 50  # Every 15 days
    sparse_spikes += np.random.normal(5, 2, 90).clip(0, 20)
    result = classify(sparse_spikes, "MEDIUM")
    print_result("Sparse periodic spikes every 15 days", sparse_spikes, result, "RECURRING")
    if result.state.value != "RECURRING":
        failures.append(("1.2 Sparse periodic", "RECURRING", result.state.value))
    
    # Test 1.3: Percentage data with high spikes (like Image 3 - Food Quality)
    np.random.seed(113)
    pct_spikes = np.random.normal(30, 10, 90).clip(0, 60)
    pct_spikes[[5, 20, 35, 50, 65, 80]] = 100  # 100% spikes every 15 days
    result = classify(pct_spikes, "MEDIUM")
    print_result("Percentage data with 100% spikes", pct_spikes, result, "RECURRING")
    if result.state.value != "RECURRING":
        failures.append(("1.3 Pct 100% spikes", "RECURRING", result.state.value))
    
    # Test 1.4: Low baseline with high spikes
    np.random.seed(114)
    low_baseline = np.random.normal(5, 2, 90).clip(0, 15)
    low_baseline[[7, 21, 35, 49, 63, 77]] = 45  # Spikes to 45%
    result = classify(low_baseline, "MEDIUM")
    print_result("Low baseline (5%) with 45% spikes weekly", low_baseline, result, "RECURRING")
    if result.state.value != "RECURRING":
        failures.append(("1.4 Low baseline high spikes", "RECURRING", result.state.value))
    
    # Test 1.5: Only 3 spikes but very clear
    np.random.seed(115)
    three_spikes = np.random.normal(10, 3, 60).clip(0, 20)
    three_spikes[[15, 30, 45]] = 80
    result = classify(three_spikes, "SMALL")
    print_result("Only 3 spikes but very prominent", three_spikes, result, "RECURRING")
    if result.state.value not in ["RECURRING", "CRITICAL"]:
        failures.append(("1.5 Three clear spikes", "RECURRING/CRITICAL", result.state.value))
    
    # =========================================================================
    # TEST GROUP 2: Critical Detection
    # =========================================================================
    print("\n" + "=" * 70)
    print("TEST GROUP 2: Critical Detection")
    print("=" * 70)
    
    # Test 2.1: Single recent spike after stable period
    np.random.seed(211)
    critical_single = np.random.normal(10, 3, 90).clip(0, 20)
    critical_single[-3:] = 70  # Spike in last 3 days
    result = classify(critical_single, "MEDIUM")
    print_result("Single spike at end after stable period", critical_single, result, "CRITICAL")
    if result.state.value != "CRITICAL":
        failures.append(("2.1 Single end spike", "CRITICAL", result.state.value))
    
    # Test 2.2: Burst of issues in last week
    np.random.seed(212)
    critical_burst = np.random.normal(8, 2, 90).clip(0, 15)
    critical_burst[-7:] = np.random.normal(50, 5, 7).clip(40, 60)
    result = classify(critical_burst, "MEDIUM")
    print_result("Burst of issues in last week", critical_burst, result, "CRITICAL")
    if result.state.value != "CRITICAL":
        failures.append(("2.2 Week burst", "CRITICAL", result.state.value))
    
    # Test 2.3: Gradual rise then spike (should be WORSENING, not CRITICAL)
    np.random.seed(213)
    gradual_rise = np.linspace(10, 40, 90) + np.random.normal(0, 5, 90)
    gradual_rise[-5:] = 70
    result = classify(gradual_rise, "MEDIUM")
    print_result("Gradual rise then spike", gradual_rise, result, "WORSENING")
    if result.state.value != "WORSENING":
        failures.append(("2.3 Gradual then spike", "WORSENING", result.state.value))
    
    # =========================================================================
    # TEST GROUP 3: Small Business Tiers (NANO, MICRO)
    # =========================================================================
    print("\n" + "=" * 70)
    print("TEST GROUP 3: Small Business Tiers")
    print("=" * 70)
    
    # Test 3.1: NANO tier - very sparse weekly data
    weekly_nano = np.array([0, 25, 0, 0, 30, 0, 0, 28, 0, 0, 0, 35])  # 4 spikes
    result = classify(weekly_nano, "NANO")
    print_result("NANO: 12 weeks, 4 clear spikes", weekly_nano, result, "RECURRING")
    if result.state.value != "RECURRING":
        failures.append(("3.1 NANO recurring", "RECURRING", result.state.value))
    
    # Test 3.2: MICRO tier - 30 days of data
    np.random.seed(322)
    micro_30d = np.random.normal(15, 5, 30).clip(0, 30)
    micro_30d[[7, 14, 21, 28]] = 60  # Weekly spikes
    result = classify(micro_30d, "MICRO")
    print_result("MICRO: 30 days with weekly spikes", micro_30d, result, "RECURRING")
    if result.state.value != "RECURRING":
        failures.append(("3.2 MICRO weekly", "RECURRING", result.state.value))
    
    # Test 3.3: NANO with sudden spike (should be CRITICAL)
    weekly_nano_crit = np.array([5, 8, 6, 7, 5, 6, 8, 5, 6, 7, 5, 65])  # Stable then spike
    result = classify(weekly_nano_crit, "NANO")
    print_result("NANO: Stable then spike at end", weekly_nano_crit, result, "CRITICAL")
    if result.state.value != "CRITICAL":
        failures.append(("3.3 NANO critical", "CRITICAL", result.state.value))
    
    # =========================================================================
    # TEST GROUP 4: Worsening vs Recurring
    # =========================================================================
    print("\n" + "=" * 70)
    print("TEST GROUP 4: Worsening vs Recurring Distinction")
    print("=" * 70)
    
    # Test 4.1: Rising baseline with spikes = WORSENING
    np.random.seed(411)
    rising_with_spikes = np.linspace(10, 35, 90) + np.random.normal(0, 3, 90)
    rising_with_spikes[[15, 30, 45, 60, 75]] += 25  # Periodic spikes on rising baseline
    result = classify(rising_with_spikes, "MEDIUM")
    print_result("Rising baseline with periodic spikes", rising_with_spikes, result, "WORSENING")
    if result.state.value != "WORSENING":
        failures.append(("4.1 Rising + spikes", "WORSENING", result.state.value))
    
    # Test 4.2: Flat baseline with spikes = RECURRING
    np.random.seed(412)
    flat_with_spikes = np.random.normal(15, 3, 90).clip(5, 25)
    flat_with_spikes[[14, 28, 42, 56, 70, 84]] = 55  # Biweekly spikes
    result = classify(flat_with_spikes, "MEDIUM")
    print_result("Flat baseline with biweekly spikes", flat_with_spikes, result, "RECURRING")
    if result.state.value != "RECURRING":
        failures.append(("4.2 Flat + biweekly", "RECURRING", result.state.value))
    
    # =========================================================================
    # TEST GROUP 5: Percentage Data Edge Cases (0-100%)
    # =========================================================================
    print("\n" + "=" * 70)
    print("TEST GROUP 5: Percentage Data Edge Cases")
    print("=" * 70)
    
    # Test 5.1: High baseline with even higher spikes
    np.random.seed(511)
    high_baseline = np.random.normal(60, 10, 90).clip(40, 80)
    high_baseline[[10, 25, 40, 55, 70, 85]] = 100
    result = classify(high_baseline, "LARGE")
    print_result("High baseline (60%) with 100% spikes", high_baseline, result, "RECURRING")
    if result.state.value != "RECURRING":
        failures.append(("5.1 High baseline spikes", "RECURRING", result.state.value))
    
    # Test 5.2: Very low baseline with moderate spikes
    np.random.seed(512)
    very_low = np.random.normal(3, 1, 90).clip(0, 8)
    very_low[[7, 21, 35, 49, 63, 77]] = 25  # 25% spikes on 3% baseline
    result = classify(very_low, "MEDIUM")
    print_result("Very low baseline (3%) with 25% spikes", very_low, result, "RECURRING")
    if result.state.value != "RECURRING":
        failures.append(("5.2 Very low baseline", "RECURRING", result.state.value))
    
    # =========================================================================
    # TEST GROUP 6: Truly Stable (Should NOT be flagged)
    # =========================================================================
    print("\n" + "=" * 70)
    print("TEST GROUP 6: Truly Stable (Should remain STABLE)")
    print("=" * 70)
    
    # Test 6.1: Constant with noise
    np.random.seed(611)
    constant_noise = np.random.normal(20, 5, 90).clip(10, 35)
    result = classify(constant_noise, "MEDIUM")
    print_result("Constant 20% with moderate noise", constant_noise, result, "STABLE")
    if result.state.value != "STABLE":
        failures.append(("6.1 Constant noise", "STABLE", result.state.value))
    
    # Test 6.2: Flat line with occasional small variation
    np.random.seed(612)
    flat_small_var = np.full(90, 15.0) + np.random.normal(0, 2, 90)
    result = classify(flat_small_var, "MEDIUM")
    print_result("Flat 15% with tiny variations", flat_small_var, result, "STABLE")
    if result.state.value != "STABLE":
        failures.append(("6.2 Flat tiny var", "STABLE", result.state.value))
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 70)
    print("STRESS TEST SUMMARY")
    print("=" * 70)
    
    if failures:
        print(f"\n❌ {len(failures)} FAILURES:")
        for name, expected, got in failures:
            print(f"   - {name}: expected {expected}, got {got}")
    else:
        print("\n✅ ALL TESTS PASSED!")
    
    return len(failures) == 0


def debug_specific_case():
    """Debug a specific failing case."""
    print("\n" + "=" * 70)
    print("DEBUGGING SPECIFIC CASE")
    print("=" * 70)
    
    # Replicate the Ambiance chart from Image 1
    # Weekly data: Nov 2 (15%), Nov 9 (50%), Nov 16 (15%), then zeros, Dec 14 (40%), Dec 28 (14%)
    weekly_data = np.array([15, 50, 15, 0, 0, 0, 40, 0, 14, 0, 0, 0])
    
    print(f"\nData: {weekly_data}")
    print(f"Length: {len(weekly_data)}")
    
    stats = compute_robust_statistics(weekly_data)
    print(f"\nStatistics:")
    print(f"  Baseline (median): {stats['baseline']:.1f}")
    print(f"  Threshold: {stats['threshold']:.1f}")
    print(f"  MAD: {stats['mad']:.1f}")
    
    spike_indices = detect_spikes(weekly_data, stats['threshold'])
    print(f"\nSpike indices: {spike_indices}")
    print(f"Spike values: {[weekly_data[i] for i in spike_indices]}")
    
    spike_events = group_spikes_into_events(spike_indices, n_total=len(weekly_data))
    print(f"Spike events: {spike_events}")
    print(f"Num events: {len(spike_events)}")
    
    if len(spike_events) >= 2:
        gaps = [spike_events[i]["start"] - spike_events[i-1]["end"] for i in range(1, len(spike_events))]
        print(f"Gaps: {gaps}")
        if gaps:
            print(f"Gap mean: {np.mean(gaps):.1f}, CV: {np.std(gaps)/(np.mean(gaps)+0.01):.2f}")
    
    if spike_indices:
        spike_values = [weekly_data[i] for i in spike_indices]
        avg_spike_height = np.mean(spike_values)
        spike_lift = avg_spike_height / max(stats['baseline'], 1)
        spike_diff = avg_spike_height - stats['baseline']
        print(f"\nSpike analysis:")
        print(f"  Avg spike height: {avg_spike_height:.1f}")
        print(f"  Spike lift: {spike_lift:.2f}x")
        print(f"  Spike diff: {spike_diff:.1f} percentage points")
        print(f"  Has significant spikes: {spike_lift >= 1.8 or spike_diff >= 25}")
    
    result = classify(weekly_data, "MICRO")
    print(f"\nClassification: {result.state.value} ({result.confidence})")
    print(f"Evidence: {result.evidence}")


if __name__ == "__main__":
    debug_specific_case()
    print("\n")
    success = run_stress_tests()
    sys.exit(0 if success else 1)
