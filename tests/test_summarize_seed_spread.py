"""Tests for summarize.seed_variability: the seed-to-seed spread of the
headline metrics, checked against hand-computed per-seed values on a
table whose rates differ by seed so the spread is real."""
import math

import pandas as pd
import pytest

import summarize


def results_table():
    # Two seeds with different rates. Per-seed headline values, worked out
    # by hand from these rows, are listed in seed_values below.
    rows = []
    per_seed = {
        0: {
            "Legacy": dict(H=0.02, AU=0.40, AV=0.30, FH=0.80),
            "AgentGate": dict(H=0.04, AU=0.10, AV=0.06, FH=0.90),
        },
        1: {
            "Legacy": dict(H=0.06, AU=0.60, AV=0.50, FH=0.60),
            "AgentGate": dict(H=0.02, AU=0.30, AV=0.14, FH=0.70),
        },
    }
    for seed, per_policy in per_seed.items():
        for policy, per_cls in per_policy.items():
            for cls, decline in per_cls.items():
                rows.append(dict(seed=seed, policy=policy, cls=cls,
                                 decline=decline, stepup=decline / 2,
                                 hard_decline=decline / 4))
    return pd.DataFrame(rows)


def row_for(out, policy, metric):
    rows = out[(out["policy"] == policy) & (out["metric"] == metric)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_seed_variability_agent_metric_matches_hand_computed_spread():
    out = summarize.seed_variability(results_table())
    # Legacy agent false-decline by seed: (0.40+0.30)/2 = 0.35 and
    # (0.60+0.50)/2 = 0.55. Sample std of two points 0.20 apart.
    legacy = row_for(out, "Legacy", "agent_false_decline")
    assert legacy["n_seeds"] == 2
    assert legacy["mean"] == pytest.approx(0.45)
    assert legacy["std"] == pytest.approx(math.sqrt(0.02))
    assert legacy["min"] == pytest.approx(0.35)
    assert legacy["max"] == pytest.approx(0.55)
    assert legacy["range"] == pytest.approx(0.20)


def test_seed_variability_other_metrics_match_hand_computed_values():
    out = summarize.seed_variability(results_table())
    # Legacy legit decline by seed: 0.72/3 = 0.24 and 1.16/3.
    legit = row_for(out, "Legacy", "legit_decline")
    assert legit["mean"] == pytest.approx((0.24 + 1.16 / 3) / 2)
    assert legit["min"] == pytest.approx(0.24)
    assert legit["max"] == pytest.approx(1.16 / 3)
    # Fraud is FH alone here, so its spread is the FH spread.
    fraud = row_for(out, "Legacy", "fraud_decline")
    assert fraud["mean"] == pytest.approx(0.70)
    assert fraud["std"] == pytest.approx(math.sqrt(0.02))
    # Worst legit class is AU on both seeds: 0.40 then 0.60.
    worst = row_for(out, "Legacy", "worst_legit_class_decline")
    assert worst["mean"] == pytest.approx(0.50)
    assert worst["range"] == pytest.approx(0.20)
    # Human decline: 0.02 then 0.06.
    human = row_for(out, "Legacy", "human_decline")
    assert human["mean"] == pytest.approx(0.04)
    assert human["std"] == pytest.approx(math.sqrt(0.0008))
    # Legit step-up is half the legit decline rate on each seed.
    stepup = row_for(out, "Legacy", "legit_stepup")
    assert stepup["mean"] == pytest.approx(legit["mean"] / 2)
    # AgentGate declines agents far less, and its spread is just as wide:
    # (0.10+0.06)/2 = 0.08 and (0.30+0.14)/2 = 0.22.
    gate = row_for(out, "AgentGate", "agent_false_decline")
    assert gate["mean"] == pytest.approx(0.15)
    assert gate["range"] == pytest.approx(0.14)


def test_seed_variability_covers_every_policy_and_metric_in_order():
    out = summarize.seed_variability(results_table())
    assert list(out["policy"].unique()) == ["AgentGate", "Legacy"]
    for policy in ("AgentGate", "Legacy"):
        metrics = list(out[out["policy"] == policy]["metric"])
        assert metrics == summarize.COMPARE_METRICS


def test_seed_variability_means_agree_with_summarize_results():
    table = results_table()
    out = summarize.seed_variability(table)
    summary = summarize.summarize_results(table).set_index("policy")
    averaged = [m for m in summarize.COMPARE_METRICS
                if m != "worst_legit_class_decline"]
    for policy in ("Legacy", "AgentGate"):
        for metric in averaged:
            spread = row_for(out, policy, metric)
            assert spread["mean"] == pytest.approx(summary.loc[policy, metric])
        # The worst-class metric is a max, not a mean: averaging each
        # seed's own worst class can only be at or above the worst class
        # of the seed-averaged rates summarize_results reports.
        spread = row_for(out, policy, "worst_legit_class_decline")
        assert spread["mean"] >= summary.loc[policy, "worst_legit_class_decline"]


def test_seed_variability_can_filter_to_one_policy():
    out = summarize.seed_variability(results_table(), policy="Legacy")
    assert list(out["policy"].unique()) == ["Legacy"]
    assert len(out) == len(summarize.COMPARE_METRICS)


def test_seed_variability_rejects_an_unknown_policy():
    with pytest.raises(ValueError, match="policy not in results"):
        summarize.seed_variability(results_table(), policy="NoSuchPolicy")


def test_seed_variability_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing columns"):
        summarize.seed_variability(results_table().drop(columns=["seed"]))


def test_seed_variability_single_seed_has_zero_range_and_nan_std():
    table = results_table()
    out = summarize.seed_variability(table[table["seed"] == 0])
    legacy = row_for(out, "Legacy", "agent_false_decline")
    assert legacy["n_seeds"] == 1
    assert legacy["mean"] == pytest.approx(0.35)
    assert legacy["min"] == pytest.approx(legacy["max"])
    assert legacy["range"] == pytest.approx(0.0)
    assert math.isnan(legacy["std"])


def test_seed_variability_on_shipped_main_csv():
    table = pd.read_csv("results/main.csv")
    out = summarize.seed_variability(table, policy="Legacy")
    assert set(out["n_seeds"]) == {5}
    summary = summarize.summarize_results(table).set_index("policy")
    for metric in summarize.COMPARE_METRICS:
        spread = row_for(out, "Legacy", metric)
        if metric == "worst_legit_class_decline":
            # Per-seed worst first, then averaged: at or above the worst
            # class of the seed-averaged rates.
            assert spread["mean"] >= summary.loc["Legacy", metric]
        else:
            assert spread["mean"] == pytest.approx(summary.loc["Legacy", metric])
        assert spread["std"] >= 0
        assert spread["min"] <= spread["mean"] <= spread["max"]
        assert spread["range"] == pytest.approx(spread["max"] - spread["min"])
    # AgentGate's agent false-decline edge over Legacy is much larger
    # than Legacy's own seed-to-seed range, so the headline gap is not
    # seed noise on the shipped table.
    full = summarize.seed_variability(table).set_index(["policy", "metric"])
    gate_mean = full.loc[("AgentGate", "agent_false_decline"), "mean"]
    legacy = full.loc[("Legacy", "agent_false_decline")]
    assert summary.loc["Legacy", "agent_false_decline"] - gate_mean > legacy["range"]
