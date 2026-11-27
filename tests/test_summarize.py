"""Tests for summarize.py: headline rates from raw decisions and from a
run.py results table, checked against hand-computed values."""
import numpy as np
import pandas as pd
import pytest

import sim
import summarize


def sessions():
    # 4 humans, 4 verified agents, 4 manual fraud sessions.
    return pd.DataFrame({
        "cls": ["H"] * 4 + ["AV"] * 4 + ["FH"] * 4,
        "y": [0] * 8 + [1] * 4,
    })


def test_summarize_decisions_headline_rates():
    df = sessions()
    pre = np.array(["approve", "decline", "stepup", "approve",
                    "decline", "stepup", "approve", "approve",
                    "decline", "decline", "approve", "stepup"], dtype=object)
    final = np.array(["approve", "decline", "approve", "approve",
                      "decline", "decline", "approve", "approve",
                      "decline", "decline", "approve", "decline"], dtype=object)
    out = summarize.summarize_decisions(df, pre, final)
    assert out["human_decline_rate"] == pytest.approx(0.25)
    assert out["agent_false_decline_rate"] == pytest.approx(0.5)
    assert out["legit_decline_rate"] == pytest.approx(3 / 8)
    assert out["fraud_decline_rate"] == pytest.approx(0.75)
    assert out["legit_stepup_rate"] == pytest.approx(0.25)


def test_summarize_decisions_per_class():
    df = sessions()
    pre = np.array(["stepup"] * 4 + ["approve"] * 8, dtype=object)
    final = np.array(["approve"] * 4 + ["decline"] * 2 + ["approve"] * 6, dtype=object)
    out = summarize.summarize_decisions(df, pre, final)
    assert out["per_class"]["H"] == dict(n=4, decline=0.0, stepup=1.0, hard_decline=0.0)
    assert out["per_class"]["AV"]["decline"] == pytest.approx(0.5)
    assert out["per_class"]["FH"]["n"] == 4


def test_summarize_decisions_rejects_bad_input():
    df = sessions()
    good = np.array(["approve"] * len(df), dtype=object)
    with pytest.raises(ValueError, match="match the session count"):
        summarize.summarize_decisions(df, good[:3], good)
    with pytest.raises(ValueError, match="unknown decisions"):
        bad = good.copy(); bad[0] = "review"
        summarize.summarize_decisions(df, bad, good)
    with pytest.raises(ValueError, match="unknown decisions"):
        bad_final = good.copy(); bad_final[0] = "stepup"
        summarize.summarize_decisions(df, good, bad_final)


def results_table():
    rows = []
    rates = {
        "Legacy": dict(H=0.02, AU=0.40, AV=0.30, FH=0.80, FB=0.90, FAU=0.50, FAV=0.20, FHJ=0.10, FSP=0.95),
        "AgentGate": dict(H=0.02, AU=0.10, AV=0.04, FH=0.85, FB=0.90, FAU=0.60, FAV=0.40, FHJ=0.30, FSP=0.95),
    }
    for seed in (0, 1):
        for policy, per_cls in rates.items():
            for cls, decline in per_cls.items():
                rows.append(dict(seed=seed, policy=policy, cls=cls, decline=decline,
                                 stepup=0.05, hard_decline=decline / 2))
    return pd.DataFrame(rows)


def test_summarize_results_combines_classes():
    out = summarize.summarize_results(results_table()).set_index("policy")
    legacy = out.loc["Legacy"]
    assert legacy["agent_false_decline"] == pytest.approx(0.35)
    assert legacy["legit_decline"] == pytest.approx((0.02 + 0.40 + 0.30) / 3)
    assert legacy["human_decline"] == pytest.approx(0.02)
    assert legacy["worst_legit_class_decline"] == pytest.approx(0.40)
    fraud = [0.80, 0.90, 0.50, 0.20, 0.10, 0.95]
    assert legacy["fraud_decline"] == pytest.approx(sum(fraud) / len(fraud))


def test_summarize_results_sorts_by_agent_false_decline():
    out = summarize.summarize_results(results_table())
    assert list(out["policy"]) == ["AgentGate", "Legacy"]


def test_summarize_results_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing columns"):
        summarize.summarize_results(results_table().drop(columns=["stepup"]))


def test_load_and_summarize_round_trip(tmp_path):
    path = tmp_path / "main.csv"
    results_table().to_csv(path, index=False)
    out = summarize.load_and_summarize(path)
    assert set(out["policy"]) == {"Legacy", "AgentGate"}


def test_summarize_results_on_shipped_main_csv():
    out = summarize.load_and_summarize("results/main.csv").set_index("policy")
    assert "AgentGate" in out.index and "Legacy" in out.index
    # The paper's central claim, checked on the shipped numbers: AgentGate
    # falsely declines legitimate agents far less often than Legacy.
    assert out.loc["AgentGate", "agent_false_decline"] < out.loc["Legacy", "agent_false_decline"]
