import pathlib

import pandas as pd
import pytest

import summarize

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"
FUNCTIONS = [summarize.summarize_results, summarize.per_class_rates,
             summarize.seed_variability, summarize.compare_policies]


@pytest.mark.parametrize("name,column", [("fewshot.csv", "few_shot"), ("sweep.csv", "param/value")])
def test_tables_with_several_settings_are_refused(name, column):
    table = pd.read_csv(RESULTS / name)
    for function in FUNCTIONS:
        with pytest.raises(ValueError, match=column):
            function(table)


def test_one_setting_still_summarizes():
    table = pd.read_csv(RESULTS / "fewshot.csv")
    assert len(summarize.summarize_results(table[table.few_shot == 25]))
    sweep = pd.read_csv(RESULTS / "sweep.csv")
    one = sweep[(sweep.param == "humanize") & (sweep["value"] == 0.4)]
    assert len(summarize.summarize_results(one))
