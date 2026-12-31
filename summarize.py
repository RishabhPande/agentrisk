"""Summary metrics for AgentRisk policy decisions.

run.py reports decline, step-up and hard-decline rates per session class.
That is the raw material, but the questions a new policy has to answer are
one level up: how often are legitimate agents falsely declined, how does
that compare with legitimate humans, and how much fraud is still caught.
This module computes those headline numbers in two places:

- summarize_decisions works on one scored session set, from the pre-step-up
  and final decision arrays a policy produced.
- summarize_results works on a results table in the format run.py writes
  to results/main.csv (one row per seed, policy and class), averaging the
  per-class rates across seeds.
- compare_policies takes the same results table and reports every other
  policy as a delta against one named baseline policy, so a candidate can
  be read as "this much better or worse than Legacy" in one table.
- per_class_rates takes the same results table and reports the decline,
  step-up and hard-decline rate for every policy and session class,
  averaged across seeds, so a headline rate can be traced back to the
  class that drives it.
- seed_variability takes the same results table and reports, for every
  policy and headline metric, how much that metric moves from seed to
  seed (mean, standard deviation, min, max and range across seeds), so a
  gap between two policies can be weighed against seed noise instead of
  being read off the averaged table alone.

Only numpy and pandas are needed, so the summaries can run without
training a model.
"""
import numpy as np
import pandas as pd

import sim

AGENT_LEGIT = ["AU", "AV"]
DECISIONS_PRE = {"approve", "decline", "stepup"}
DECISIONS_FINAL = {"approve", "decline"}
RESULT_COLUMNS = {"seed", "policy", "cls", "decline", "stepup", "hard_decline"}


def _check_decisions(values, allowed, name):
    seen = set(pd.unique(values))
    bad = seen - allowed
    if bad:
        raise ValueError(f"{name} contains unknown decisions: {sorted(bad)}")


def _check_single_setting(results):
    """Refuse to average rows that come from different experiment settings."""
    for columns in (["few_shot"], ["param", "value"]):
        if set(columns) <= set(results.columns):
            settings = results[columns].drop_duplicates()
            if len(settings) > 1:
                raise ValueError(
                    f"results table mixes {len(settings)} {'/'.join(columns)} settings; "
                    "filter to one setting first")


def summarize_decisions(df, dec_pre, dec_final):
    """Headline rates for one policy on one scored session set.

    df needs the cls and y columns sim.generate produces. dec_pre holds the
    decisions before step-up resolution (approve, decline or stepup) and
    dec_final the decisions after it (approve or decline). Returns a dict
    with one entry per class under "per_class" plus the headline rates the
    evaluation protocol asks for.
    """
    if len(dec_pre) != len(df) or len(dec_final) != len(df):
        raise ValueError("decision arrays must match the session count")
    pre = np.asarray(dec_pre, dtype=object)
    final = np.asarray(dec_final, dtype=object)
    _check_decisions(pre, DECISIONS_PRE, "dec_pre")
    _check_decisions(final, DECISIONS_FINAL, "dec_final")

    per_class = {}
    for cls in df["cls"].unique():
        rows = (df["cls"] == cls).values
        per_class[cls] = dict(
            n=int(rows.sum()),
            decline=float((final[rows] == "decline").mean()),
            stepup=float((pre[rows] == "stepup").mean()),
            hard_decline=float((pre[rows] == "decline").mean()),
        )

    def decline_rate(mask):
        if mask.sum() == 0:
            return float("nan")
        return float((final[mask] == "decline").mean())

    legit = (df["y"] == 0).values
    fraud = (df["y"] == 1).values
    agent = df["cls"].isin(AGENT_LEGIT).values
    human = (df["cls"] == "H").values
    return dict(
        per_class=per_class,
        legit_decline_rate=decline_rate(legit),
        agent_false_decline_rate=decline_rate(agent),
        human_decline_rate=decline_rate(human),
        fraud_decline_rate=decline_rate(fraud),
        legit_stepup_rate=float((pre[legit] == "stepup").mean()) if legit.sum() else float("nan"),
    )


def summarize_results(results):
    """Headline rates per policy from a run.py results table.

    Averages each class rate across seeds first, then combines classes, so
    every class counts equally no matter how many sessions it had. Returns
    a DataFrame sorted by agent false-decline rate, lowest first.
    """
    missing = RESULT_COLUMNS - set(results.columns)
    if missing:
        raise ValueError(f"results table is missing columns: {sorted(missing)}")
    _check_single_setting(results)
    by_class = results.groupby(["policy", "cls"], as_index=False)[["decline", "stepup", "hard_decline"]].mean()
    rows = []
    for policy, group in by_class.groupby("policy"):
        rates = group.set_index("cls")["decline"]
        legit_classes = [c for c in sim.LEGIT if c in rates.index]
        fraud_classes = [c for c in sim.ERA1_FRAUD + sim.ERA2_FRAUD if c in rates.index]
        agent_classes = [c for c in AGENT_LEGIT if c in rates.index]
        rows.append(dict(
            policy=policy,
            agent_false_decline=float(rates[agent_classes].mean()) if agent_classes else float("nan"),
            legit_decline=float(rates[legit_classes].mean()) if legit_classes else float("nan"),
            human_decline=float(rates["H"]) if "H" in rates.index else float("nan"),
            fraud_decline=float(rates[fraud_classes].mean()) if fraud_classes else float("nan"),
            worst_legit_class_decline=float(rates[legit_classes].max()) if legit_classes else float("nan"),
            legit_stepup=float(group[group["cls"].isin(legit_classes)]["stepup"].mean()) if legit_classes else float("nan"),
        ))
    return pd.DataFrame(rows).sort_values("agent_false_decline", ignore_index=True)


COMPARE_METRICS = ["agent_false_decline", "legit_decline", "human_decline",
                   "fraud_decline", "worst_legit_class_decline", "legit_stepup"]


def compare_policies(results, baseline="Legacy"):
    """Headline rates for every policy as deltas against a baseline policy.

    Runs summarize_results on the table, then subtracts the baseline row
    from every other policy. A negative agent_false_decline_delta means the
    policy falsely declines legitimate agents less often than the baseline;
    a positive fraud_decline_delta means it declines more fraud. Rows are
    sorted by agent false-decline delta, biggest improvement first. Raises
    ValueError when the baseline policy is not in the table.
    """
    summary = summarize_results(results).set_index("policy")
    if baseline not in summary.index:
        raise ValueError(f"baseline policy not in results table: {baseline!r}")
    base = summary.loc[baseline]
    rows = []
    for policy, row in summary.iterrows():
        if policy == baseline:
            continue
        entry = dict(policy=policy, baseline=baseline)
        for metric in COMPARE_METRICS:
            entry[f"{metric}_delta"] = float(row[metric] - base[metric])
        rows.append(entry)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("agent_false_decline_delta", ignore_index=True)


def per_class_rates(results, policy=None):
    """Per-class rates for one policy, or every policy, from a results table.

    Averages decline, stepup and hard_decline across seeds for each policy
    and session class, the same averaging summarize_results uses before it
    combines classes. Each row also carries the class group the evaluation
    protocol groups by: "legit" for the classes in sim.LEGIT, "fraud" for
    the era-1 and era-2 fraud classes, and "other" for a class in neither
    list. Rows are sorted by policy, then by decline rate, highest first,
    so the class a policy treats worst sits at the top of its block.
    Raises ValueError when the table is missing columns or when a named
    policy is not in the table.
    """
    missing = RESULT_COLUMNS - set(results.columns)
    if missing:
        raise ValueError(f"results table is missing columns: {sorted(missing)}")
    _check_single_setting(results)
    table = results
    if policy is not None:
        if policy not in set(table["policy"]):
            raise ValueError(f"policy not in results table: {policy!r}")
        table = table[table["policy"] == policy]
    by_class = table.groupby(["policy", "cls"], as_index=False)[
        ["decline", "stepup", "hard_decline"]].mean()
    legit = set(sim.LEGIT)
    fraud = set(sim.ERA1_FRAUD + sim.ERA2_FRAUD)
    by_class["group"] = [
        "legit" if cls in legit else "fraud" if cls in fraud else "other"
        for cls in by_class["cls"]
    ]
    return by_class.sort_values(
        ["policy", "decline", "cls"],
        ascending=[True, False, True], ignore_index=True)


def _headline_for_group(group):
    """Headline metrics for one policy on one slice of a results table.

    group holds one row per session class (rates already averaged within
    the slice). Classes absent from the slice give nan for their metric,
    the same convention summarize_results uses.
    """
    rates = group.set_index("cls")["decline"]
    legit_classes = [c for c in sim.LEGIT if c in rates.index]
    fraud_classes = [c for c in sim.ERA1_FRAUD + sim.ERA2_FRAUD if c in rates.index]
    agent_classes = [c for c in AGENT_LEGIT if c in rates.index]
    return dict(
        agent_false_decline=float(rates[agent_classes].mean()) if agent_classes else float("nan"),
        legit_decline=float(rates[legit_classes].mean()) if legit_classes else float("nan"),
        human_decline=float(rates["H"]) if "H" in rates.index else float("nan"),
        fraud_decline=float(rates[fraud_classes].mean()) if fraud_classes else float("nan"),
        worst_legit_class_decline=float(rates[legit_classes].max()) if legit_classes else float("nan"),
        legit_stepup=float(group[group["cls"].isin(legit_classes)]["stepup"].mean()) if legit_classes else float("nan"),
    )


def seed_variability(results, policy=None):
    """Seed-to-seed spread of the headline metrics, per policy.

    Computes the headline metrics separately for each seed, then reports
    the mean, sample standard deviation, min, max and range of each metric
    across seeds, one row per policy and metric in COMPARE_METRICS order.
    For the averaged metrics the mean matches the value summarize_results
    reports for that policy, because averaging per-seed class means across
    seeds is the same as averaging each class across seeds first. The one
    exception is worst_legit_class_decline: summarize_results takes the
    worst class of the seed-averaged rates, while here each seed's own
    worst class is taken first and then averaged, so this mean is at
    least as high and shows how bad the worst legit class gets on a
    single seed, not just on average.
    The standard deviation is nan when a policy has a single seed, where a
    spread cannot be estimated; min, max and range are still exact.
    Raises ValueError when the table is missing columns or when a named
    policy is not in the table.
    """
    missing = RESULT_COLUMNS - set(results.columns)
    if missing:
        raise ValueError(f"results table is missing columns: {sorted(missing)}")
    _check_single_setting(results)
    table = results
    if policy is not None:
        if policy not in set(table["policy"]):
            raise ValueError(f"policy not in results table: {policy!r}")
        table = table[table["policy"] == policy]
    per_seed = []
    grouped = table.groupby(["seed", "policy", "cls"], as_index=False)[
        ["decline", "stepup", "hard_decline"]].mean()
    for (seed, pol), group in grouped.groupby(["seed", "policy"]):
        entry = dict(seed=seed, policy=pol)
        entry.update(_headline_for_group(group))
        per_seed.append(entry)
    per_seed = pd.DataFrame(per_seed)
    rows = []
    for pol in sorted(per_seed["policy"].unique()):
        seeds = per_seed[per_seed["policy"] == pol]
        for metric in COMPARE_METRICS:
            values = seeds[metric].astype(float)
            rows.append(dict(
                policy=pol,
                metric=metric,
                n_seeds=int(seeds["seed"].nunique()),
                mean=float(values.mean()),
                std=float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
                min=float(values.min()),
                max=float(values.max()),
                range=float(values.max() - values.min()),
            ))
    return pd.DataFrame(rows)


def load_and_summarize(path):
    """Read a results CSV in run.py format and return summarize_results on it."""
    return summarize_results(pd.read_csv(path))


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "results/main.csv"
    table = pd.read_csv(path)
    try:
        if len(sys.argv) > 2 and sys.argv[2] == "--per-class":
            policy = sys.argv[3] if len(sys.argv) > 3 else None
            print(per_class_rates(table, policy=policy).to_string(index=False))
        elif len(sys.argv) > 2 and sys.argv[2] == "--seed-spread":
            policy = sys.argv[3] if len(sys.argv) > 3 else None
            print(seed_variability(table, policy=policy).to_string(index=False))
        elif len(sys.argv) > 2:
            print(compare_policies(table, baseline=sys.argv[2]).to_string(index=False))
        else:
            print(summarize_results(table).to_string(index=False))
    except ValueError as error:
        sys.exit(f"error: {error}")
