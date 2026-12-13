"""Tests for summarize.per_class_rates: per-class decline, step-up and
hard-decline rates averaged across seeds, checked against hand-computed
values on a table whose rates differ by seed so the averaging is real."""
import pandas as pd
import pytest

import summarize


def results_table():
    # Two seeds with different rates, so a mean across seeds differs from
    # either seed on its own. Step-up and hard-decline move with decline.
    rows = []
    per_seed = {
        0: {
            "Legacy": dict(H=0.02, AU=0.40, FH=0.80),
            "AgentGate": dict(H=0.04, AU=0.10, FH=0.90),
        },
        1: {
            "Legacy": dict(H=0.06, AU=0.60, FH=0.60),
            "AgentGate": dict(H=0.02, AU=0.30, FH=0.70),
        },
    }
    for seed, per_policy in per_seed.items():
        for policy, per_cls in per_policy.items():
            for cls, decline in per_cls.items():
                rows.append(dict(seed=seed, policy=policy, cls=cls,
                                 decline=decline, stepup=decline / 2,
                                 hard_decline=decline / 4))
    return pd.DataFrame(rows)


def test_per_class_rates_averages_across_seeds():
    out = summarize.per_class_rates(results_table())
    legacy_au = out[(out["policy"] == "Legacy") & (out["cls"] == "AU")].iloc[0]
    assert legacy_au["decline"] == pytest.approx((0.40 + 0.60) / 2)
    assert legacy_au["stepup"] == pytest.approx((0.20 + 0.30) / 2)
    assert legacy_au["hard_decline"] == pytest.approx((0.10 + 0.15) / 2)
    gate_fh = out[(out["policy"] == "AgentGate") & (out["cls"] == "FH")].iloc[0]
    assert gate_fh["decline"] == pytest.approx((0.90 + 0.70) / 2)


def test_per_class_rates_labels_class_groups():
    out = summarize.per_class_rates(results_table())
    groups = {(row.policy, row.cls): row.group for row in out.itertuples()}
    assert groups[("Legacy", "H")] == "legit"
    assert groups[("Legacy", "AU")] == "legit"
    assert groups[("Legacy", "FH")] == "fraud"


def test_per_class_rates_marks_a_class_in_neither_list_as_other():
    table = results_table()
    extra = table[(table["policy"] == "Legacy") & (table["cls"] == "H")].copy()
    extra["cls"] = "ZZ"
    out = summarize.per_class_rates(pd.concat([table, extra], ignore_index=True))
    zz = out[out["cls"] == "ZZ"].iloc[0]
    assert zz["group"] == "other"


def test_per_class_rates_sorts_worst_class_first_within_a_policy():
    out = summarize.per_class_rates(results_table(), policy="Legacy")
    assert list(out["cls"]) == ["FH", "AU", "H"]
    assert list(out["policy"].unique()) == ["Legacy"]


def test_per_class_rates_rejects_an_unknown_policy():
    with pytest.raises(ValueError, match="policy not in results"):
        summarize.per_class_rates(results_table(), policy="NoSuchPolicy")


def test_per_class_rates_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing columns"):
        summarize.per_class_rates(results_table().drop(columns=["hard_decline"]))


def test_per_class_rates_agrees_with_summarize_results():
    table = results_table()
    per_class = summarize.per_class_rates(table)
    legacy = per_class[per_class["policy"] == "Legacy"]
    legit_mean = legacy[legacy["group"] == "legit"]["decline"].mean()
    summary = summarize.summarize_results(table).set_index("policy")
    assert legit_mean == pytest.approx(summary.loc["Legacy", "legit_decline"])
    legit_only = legacy[legacy["group"] == "legit"]
    assert legit_only["decline"].max() == pytest.approx(
        summary.loc["Legacy", "worst_legit_class_decline"])


def test_per_class_rates_on_shipped_main_csv():
    table = pd.read_csv("results/main.csv")
    out = summarize.per_class_rates(table, policy="Legacy")
    direct = table[table["policy"] == "Legacy"].groupby("cls")["decline"].mean()
    for cls, decline in direct.items():
        row = out[out["cls"] == cls].iloc[0]
        assert row["decline"] == pytest.approx(decline)
    # Every class the shipped table reports for Legacy appears exactly once.
    assert sorted(out["cls"]) == sorted(direct.index)
