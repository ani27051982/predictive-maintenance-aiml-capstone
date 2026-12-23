"""Engine Fault Check: a Streamlit app around the model that the GitHub workflow commits to models/."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
# Sensor name used by the model: (label, lowest and highest value accepted, step)
SENSORS = {
    "Engine_RPM": ("Engine speed (rpm)", 0.0, 3000.0, 10.0),
    "Lub_Oil_Pressure": ("Oil pressure", 0.0, 10.0, 0.1),
    "Fuel_Pressure": ("Fuel pressure", 0.0, 25.0, 0.1),
    "Coolant_Pressure": ("Coolant pressure", 0.0, 10.0, 0.1),
    "Lub_Oil_Temperature": ("Oil temperature (°C)", 50.0, 120.0, 0.5),
    "Coolant_Temperature": ("Coolant temperature (°C)", 50.0, 200.0, 0.5),
}
FEATURES = list(SENSORS)
SHORT_NAMES = {"lub_oil_temp": "Lub_Oil_Temperature", "coolant_temp": "Coolant_Temperature",
               **{name.lower(): name for name in FEATURES}}
ADVICE = {"High": "Inspect this engine first.", "Medium": "Book an inspection soon.",
          "Lower": "Keep it on its normal service schedule. A lower risk is not a clean bill of health."}


@st.cache_resource
def load_model():
    """Load the committed model and the facts the workflow saved with it."""
    model = joblib.load(ROOT / "models" / "best_model.joblib")
    details = json.loads((ROOT / "models" / "best_model_metadata.json").read_text())
    evaluation = json.loads((ROOT / "reports" / "evaluation.json").read_text())
    return model, details, evaluation


def fault_probability(model, frame):
    return model.predict_proba(frame[FEATURES])[:, 1]


def risk_band(probability, bands):
    """The risk band for a probability, with the share of tested engines in it that were faulty."""
    return next(b for b in reversed(bands) if probability >= b["from"])


def what_moved_it(model, reading, typical):
    """Change in fault probability if one sensor at a time went back to its typical value."""
    now = fault_probability(model, reading)[0]
    tries = pd.concat([reading.assign(**{f: typical[f]}) for f in FEATURES], ignore_index=True)
    effect = (now - fault_probability(model, tries)) * 100
    return pd.DataFrame({"Sensor": [SENSORS[f][0] for f in FEATURES], "Reading": reading.iloc[0].to_numpy(),
                         "Typical engine": [typical[f] for f in FEATURES],
                         "Effect on risk (points)": effect.round(1)}).sort_values(
        "Effect on risk (points)", key=abs, ascending=False)


def read_batch(file):
    """Read an uploaded CSV. Returns the six sensor columns, or a message that says what is wrong."""
    try:
        table = pd.read_csv(file)
    except (ValueError, UnicodeDecodeError):
        return None, "This file could not be read as a CSV."
    table = table.rename(columns=lambda c: SHORT_NAMES.get(str(c).strip().replace(" ", "_").lower(), c))
    missing = [f for f in FEATURES if f not in table.columns]
    if missing:
        return None, "Missing columns: " + ", ".join(missing)
    if len(table) == 0 or len(table) > 20000:
        return None, "Please upload between 1 and 20,000 engines."
    readings = table[FEATURES].apply(pd.to_numeric, errors="coerce")
    bad = int(readings.isna().any(axis=1).sum())
    if bad:
        return None, f"{bad} rows have a missing or non-numeric reading. Please correct them first."
    return table.assign(**readings), None


def main():
    st.set_page_config(page_title="Engine Fault Check", page_icon="🔧", layout="wide")
    model, details, evaluation = load_model()
    bands = evaluation["risk_bands"]

    st.title("Engine Fault Check")
    st.write("Enter six sensor readings to see how likely the engine is to be faulty.")
    with st.sidebar:
        st.header("About the model")
        st.write(f"**{details['model']}**, trained on {details['train_rows']:,} engine readings and tested on "
                 f"{details['test_rows']:,} others.")
        st.metric("Faults caught in testing", f"{details['metrics']['test_faulty_recall']:.0%}")
        st.metric("Alerts that were right", f"{details['metrics']['test_faulty_precision']:.0%}")
        level = st.slider("Alert level", 0.10, 0.90, 0.50, 0.05,
                          help="An engine is called faulty at or above this probability. Lower it to miss fewer "
                               "faults, at the price of more false alarms.")
        st.caption("Capstone project by Animesh Kumar Dubey. It supports an inspection decision and does not replace one.")

    one, many = st.tabs(["One engine", "Many engines (CSV)"])
    with one:
        with st.form("readings"):
            columns = st.columns(3)
            values = {name: columns[i % 3].number_input(label, low, high, float(round(details["typical_reading"][name], 1)), step)
                      for i, (name, (label, low, high, step)) in enumerate(SENSORS.items())}
            pressed = st.form_submit_button("Check this engine", type="primary")
        # The inputs become a one-row dataframe with the same columns the model was trained on.
        reading = pd.DataFrame([values], columns=FEATURES)
        st.caption("Readings sent to the model")
        st.dataframe(reading, hide_index=True, width="stretch")
        if pressed:
            probability = float(fault_probability(model, reading)[0])
            band = risk_band(probability, bands)
            left, right = st.columns([1, 2])
            left.metric("Fault probability", f"{probability:.0%}")
            if probability >= level:
                right.error(f"**Prediction: faulty.** {ADVICE[band['band']]}")
            else:
                right.success(f"**Prediction: normal.** {ADVICE['Lower']}")
            st.write(f"Risk band: **{band['band']}**. In testing, {band['really_faulty']:.0%} of the engines in this "
                     "band were really faulty.")
            outside = [SENSORS[f][0] for f in FEATURES
                       if not details["training_range"][f][0] <= values[f] <= details["training_range"][f][1]]
            if outside:
                st.warning("Outside the range the model has seen, so trust this result less: " + ", ".join(outside))
            st.subheader("What moved the result")
            st.caption("How the probability would change if one sensor at a time went back to a typical value. "
                       "A plus sign means the reading raises the risk.")
            st.dataframe(what_moved_it(model, reading, details["typical_reading"]), hide_index=True, width="stretch",
                         column_config={"Effect on risk (points)": st.column_config.NumberColumn(format="%+.1f")})
    with many:
        st.write("Upload a CSV with the six sensor columns. The engines come back with the riskiest first.")
        example = pd.DataFrame([details["typical_reading"]], columns=FEATURES)
        st.download_button("Download an example file", example.to_csv(index=False), "example_engines.csv", "text/csv")
        file = st.file_uploader("Engine readings", type="csv")
        if file is not None:
            table, problem = read_batch(file)
            if problem:
                st.error(problem)
            else:
                chance = fault_probability(model, table)
                table = table.assign(Fault_Probability=chance.round(3),
                                     Risk_Band=[risk_band(p, bands)["band"] for p in chance],
                                     Prediction=["Faulty" if p >= level else "Normal" for p in chance])
                table = table.sort_values("Fault_Probability", ascending=False)
                st.write(f"**{int((chance >= level).sum()):,} of {len(table):,} engines** are at or above the alert level.")
                st.dataframe(table, hide_index=True, width="stretch")
                st.download_button("Download the ranked list", table.to_csv(index=False), "ranked_engines.csv", "text/csv")


if __name__ == "__main__":
    main()
