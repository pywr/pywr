"""Tests for passing pandas data, which may be backed by read-only arrays, to pywr."""

import numpy as np
import pandas
import pytest

from pywr.core import Input, Model, Scenario, Storage
from pywr.dataframe_tools import read_dataframe
from pywr.parameters import (
    ArrayIndexedParameter,
    ArrayIndexedScenarioMonthlyFactorsParameter,
    ArrayIndexedScenarioParameter,
    ControlCurveParameter,
)
from pywr.recorders import FlowDurationCurveRecorder, StorageDurationCurveRecorder


@pytest.fixture
def model():
    return Model()


def test_array_indexed_parameter(model):
    ArrayIndexedParameter(model, pandas.Series([1.0, 2.0, 3.0]))


def test_array_indexed_scenario_parameter(model):
    scenario = Scenario(model, "A", size=2)
    df = pandas.DataFrame([[1.0, 2.0], [3.0, 4.0]])
    ArrayIndexedScenarioParameter(model, scenario, df)


def test_array_indexed_scenario_monthly_factors_parameter(model):
    scenario = Scenario(model, "A", size=2)
    values = pandas.Series([1.0, 2.0, 3.0])
    factors = pandas.DataFrame(np.ones((2, 12)))
    ArrayIndexedScenarioMonthlyFactorsParameter(model, scenario, values, factors)


def test_control_curve_parameter(model):
    storage = Storage(model, "S", max_volume=10, initial_volume=5)
    values = pandas.Series([1.0, 2.0])
    p = ControlCurveParameter(model, storage, [0.5], values=values)
    np.testing.assert_allclose(p.values, values)


def test_duration_curve_recorders(model):
    percentiles = pandas.Series([10.0, 50.0, 90.0])
    node = Input(model, "I")
    storage = Storage(model, "S", max_volume=10, initial_volume=5)
    FlowDurationCurveRecorder(model, node, percentiles)
    StorageDurationCurveRecorder(model, storage, percentiles)


def test_user_combinations(model):
    Scenario(model, "A", size=2)
    combinations = pandas.DataFrame({"A": [0, 1]}, dtype=np.int32)
    model.scenarios.user_combinations = combinations
    np.testing.assert_array_equal(model.scenarios.user_combinations, combinations)


def test_unparsed_dates_raise(model, tmp_path):
    """An index that could not be parsed as dates raises a clear error."""
    path = tmp_path / "bad_dates.csv"
    path.write_text("Date,flow\n2015-01-01,1.0\nnot-a-date,2.0\n")
    data = {"url": str(path), "index_col": 0, "parse_dates": True}
    with pytest.raises(TypeError, match="Invalid DataFrame index type"):
        read_dataframe(model, data)
