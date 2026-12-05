"""Tests for summarize.compare_policies: headline rates as deltas against
a named baseline policy, checked against hand-computed values."""
import pandas as pd
import pytest

import summarize


def results_table(extra=None):
    rows = []
    rates = {
        "Legacy": dict(H=0.02, AU=0.40, AV=0.30, FH=0.80, FB=0.90, FAU=0.50, FAV=0.20, FHJ=0.10, FSP=0.95),
        "AgentGate": dict(H=0.02, AU=0.10, AV=0.04, FH=0.85, FB=0.90, FAU=0.60, FAV=0.40, FHJ=0.30, FSP=0.95),
    }
    if extra:
        rates.update(extra)
    for seed in (0, 1):
        for policy, per_cls in rates.items():
            for cls, decline in per_cls.items():
                rows.append(dict(seed=seed, policy=policy, cls=cls, decline=decline,
                                 stepup=0.05, hard_decline=decline / 2))
    return pd.DataFrame(rows)


def test_compare_policies_deltas_match_hand_computed_values():
    out = summarize.compare_policies(results_table()).set_index("policy")
    gate = out.loc["AgentGate"]
    assert gate["baseline"] == "Legacy"
    assert gate["agent_false_decline_delta"] == pytest.approx(0.07 - 0.35)
    assert gate["legit_decline_delta"] == pytest.approx((0.02 + 0.10 + 0.04) / 3 - (0.02 + 0.40 + 0.30) / 3)
    assert gate["human_decline_delta"] == pytest.approx(0.0)
    legacy_fraud = (0.80 + 0.90 + 0.50 + 0.20 + 0.10 + 0.95) / 6
    gate_fraud = (0.85 + 0.90 + 0.60 + 0.40 + 0.30 + 0.95) / 6
    assert gate["fraud_decline_delta"] == pytest.approx(gate_fraud - legacy_fraud)
    assert gate["worst_legit_class_decline_delta"] == pytest.approx(0.10 - 0.40)
    assert gate["legit_stepup_delta"] == pytest.approx(0.0)


def test_compare_policies_excludes_the_baseline_itself():
    out = summarize.compare_policies(results_table())
    assert list(out["policy"]) == ["AgentGate"]


def test_compare_policies_can_use_another_baseline():
    out = summarize.compare_policies(results_table(), baseline="AgentGate").set_index("policy")
    assert out.loc["Legacy", "agent_false_decline_delta"] == pytest.approx(0.35 - 0.07)
    assert out.loc["Legacy", "baseline"] == "AgentGate"


def test_compare_policies_rejects_an_unknown_baseline():
    with pytest.raises(ValueError, match="baseline policy not in results"):
        summarize.compare_policies(results_table(), baseline="NoSuchPolicy")


def test_compare_policies_with_only_the_baseline_returns_empty():
    table = results_table()
    out = summarize.compare_policies(table[table["policy"] == "Legacy"])
    assert out.empty


def test_compare_policies_sorts_biggest_agent_improvement_first():
    worse = {"AllowlistOnly": dict(H=0.02, AU=0.50, AV=0.46, FH=0.80, FB=0.90,
                                   FAU=0.50, FAV=0.20, FHJ=0.10, FSP=0.95)}
    out = summarize.compare_policies(results_table(extra=worse))
    assert list(out["policy"]) == ["AgentGate", "AllowlistOnly"]
    assert out.loc[1, "agent_false_decline_delta"] == pytest.approx(0.48 - 0.35)


def test_compare_policies_on_shipped_main_csv():
    table = pd.read_csv("results/main.csv")
    out = summarize.compare_policies(table).set_index("policy")
    summary = summarize.summarize_results(table).set_index("policy")
    gate_delta = out.loc["AgentGate", "agent_false_decline_delta"]
    expected = (summary.loc["AgentGate", "agent_false_decline"]
                - summary.loc["Legacy", "agent_false_decline"])
    assert gate_delta == pytest.approx(expected)
    # The paper's central claim, in delta form: AgentGate falsely declines
    # legitimate agents less often than the Legacy baseline.
    assert gate_delta < 0
