"""The Streamlit app, using the model that this workflow run trained."""
import io
import json

import pytest
from streamlit.testing.v1 import AppTest

import app
from src.config import FEATURES, MODEL_FILE, ROOT, sha256_of


@pytest.fixture
def page():
    screen = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not screen.exception
    return screen


def field(page, name):
    """Find an input by its label."""
    return next(f for f in page.number_input if f.label == app.SENSORS[name][0])


def test_app_uses_the_model_that_was_saved():
    details = json.loads((ROOT / "models" / "best_model_metadata.json").read_text())
    assert details["model_sha256"] == sha256_of(MODEL_FILE) and details["features"] == app.FEATURES == FEATURES


def test_inputs_become_a_dataframe(page):
    field(page, "Engine_RPM").set_value(900.0)
    page.button[0].click().run()
    shown = page.dataframe[0].value
    assert list(shown.columns) == FEATURES and shown.loc[0, "Engine_RPM"] == 900


def test_slow_engine_is_called_faulty(page):
    field(page, "Engine_RPM").set_value(450.0)
    field(page, "Fuel_Pressure").set_value(12.0)
    page.button[0].click().run()
    assert "Prediction: faulty" in page.error[0].value and not page.exception
    assert page.dataframe[1].value.iloc[0]["Sensor"] == "Engine speed (rpm)"


def test_fast_engine_is_called_normal(page):
    field(page, "Engine_RPM").set_value(1500.0)
    page.button[0].click().run()
    assert "Prediction: normal" in page.success[0].value


def test_alert_level_changes_the_result(page):
    field(page, "Engine_RPM").set_value(1500.0)
    page.slider[0].set_value(0.10)
    page.button[0].click().run()
    assert "Prediction: faulty" in page.error[0].value


def test_unusual_reading_gives_a_warning(page):
    field(page, "Engine_RPM").set_value(2900.0)
    page.button[0].click().run()
    assert "Engine speed" in page.warning[0].value


GOOD = "Engine rpm,Lub oil pressure,Fuel pressure,Coolant pressure,lub oil temp,Coolant temp\n"


@pytest.mark.parametrize("text, message", [
    ("", "could not be read"), ("a,b\n1,2\n", "Missing columns"), (GOOD, "between 1 and 20,000"),
    (GOOD + "700,2,x,2,77,78\n", "1 rows have a missing")])
def test_bad_files_get_a_clear_message(text, message):
    table, problem = app.read_batch(io.StringIO(text))
    assert table is None and message in problem


def test_many_engines_are_ranked(page):
    rows = "1500,3,5,2,79,80\n450,3,12,2,76,78\n"
    page.file_uploader[0].set_value(("engines.csv", (GOOD + rows).encode(), "text/csv")).run()
    ranked = page.dataframe[-1].value
    assert not page.exception and ranked.iloc[0]["Engine_RPM"] == 450
    assert ranked["Fault_Probability"].is_monotonic_decreasing


def test_bad_upload_shows_the_message(page):
    page.file_uploader[0].set_value(("bad.csv", b"a,b\n1,2\n", "text/csv")).run()
    assert "Missing columns" in page.error[0].value
