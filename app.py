from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

import missforest_imputer  # noqa: F401  required for loading best_model.joblib


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "best_model.joblib"
CALCULATOR_METADATA_PATH = APP_DIR / "calculator_metadata.json"
MODEL_METADATA_PATH = APP_DIR / "model_metadata.json"
FEATURE_SCHEMA_PATH = APP_DIR / "feature_schema.json"


@st.cache_resource(show_spinner=False)
def load_model_bundle() -> tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]]:
    model = joblib.load(MODEL_PATH)
    calculator_metadata = json.loads(CALCULATOR_METADATA_PATH.read_text(encoding="utf-8"))
    model_metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    feature_schema = json.loads(FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
    return model, calculator_metadata, model_metadata, feature_schema


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    aliases = {"K⁺": "K+", "K＋": "K+", "K": "K+"}
    return df.rename(columns={c: aliases.get(str(c).strip(), str(c).strip()) for c in df.columns})


def coerce_model_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = normalize_columns(df)
    missing = [feature for feature in features if feature not in out.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    out = out[features].copy()
    for feature in features:
        out[feature] = pd.to_numeric(out[feature], errors="coerce")
    return out


def predict_dataframe(model: Any, df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    prob = model.predict_proba(df)[:, 1]
    result = df.copy()
    result["predicted_probability"] = prob
    result["decision_threshold"] = threshold
    result["predicted_class"] = (prob >= threshold).astype(int)
    result["prediction_label"] = result["predicted_class"].map(
        {1: "Likely conversion success", 0: "Lower predicted conversion success"}
    )
    return result


def feature_label(name: str, schema: dict[str, Any]) -> str:
    item = schema["features"].get(name, {})
    label = item.get("label", name)
    unit = item.get("unit", "")
    return f"{label} ({unit})" if unit else label


def render_single_prediction(
    model: Any,
    calculator_metadata: dict[str, Any],
    model_metadata: dict[str, Any],
    schema: dict[str, Any],
) -> None:
    features = list(calculator_metadata["selected_features"])
    threshold = float(calculator_metadata.get("best_threshold", 0.5))

    with st.form("single_prediction_form"):
        values: dict[str, float] = {}
        cols = st.columns(2)
        for index, feature in enumerate(features):
            item = schema["features"].get(feature, {})
            label = feature_label(feature, schema)
            help_text = item.get("help", "")
            target_col = cols[index % 2]
            if item.get("kind") == "binary":
                choice = target_col.selectbox(
                    label,
                    options=[0, 1],
                    format_func=lambda x: "Yes" if int(x) == 1 else "No",
                    index=int(item.get("default", 0)),
                    help=help_text,
                )
                values[feature] = float(choice)
            else:
                values[feature] = float(
                    target_col.number_input(
                        label,
                        value=float(item.get("default", calculator_metadata.get("continuous_medians", {}).get(feature, 0.0))),
                        step=float(item.get("step", 1.0)),
                        format=item.get("format", "%.2f"),
                        help=help_text,
                    )
                )
        submitted = st.form_submit_button("Predict")

    if not submitted:
        return

    frame = pd.DataFrame([values], columns=features)
    result = predict_dataframe(model, frame, threshold)
    probability = float(result.loc[0, "predicted_probability"])
    predicted_class = int(result.loc[0, "predicted_class"])

    left, middle, right = st.columns(3)
    left.metric("Predicted success probability", f"{probability:.1%}")
    middle.metric("Decision threshold", f"{threshold:.1%}")
    right.metric("Prediction", "Likely success" if predicted_class else "Lower success")

    st.progress(min(max(probability, 0.0), 1.0))
    st.dataframe(result, use_container_width=True, hide_index=True)

    external = model_metadata.get("external_validation", {})
    if external:
        st.caption(
            "Temporal external validation: "
            f"n={external.get('n')}, events={external.get('events')}, "
            f"AUC={float(external.get('auc', external.get('best_external_auc', 0.0))):.3f}."
        )


def render_batch_prediction(model: Any, calculator_metadata: dict[str, Any]) -> None:
    features = list(calculator_metadata["selected_features"])
    threshold = float(calculator_metadata.get("best_threshold", 0.5))
    uploaded = st.file_uploader("Batch CSV", type=["csv"])
    if uploaded is None:
        return

    try:
        raw = pd.read_csv(uploaded)
        frame = coerce_model_frame(raw, features)
        result = predict_dataframe(model, frame, threshold)
    except Exception as exc:
        st.error(str(exc))
        return

    st.dataframe(result, use_container_width=True, hide_index=True)
    st.download_button(
        "Download predictions",
        data=result.to_csv(index=False).encode("utf-8-sig"),
        file_name="svt_conversion_predictions.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(page_title="SVT Conversion Prediction", page_icon="📈", layout="centered")
    model, calculator_metadata, model_metadata, schema = load_model_bundle()

    st.title("SVT Conversion Prediction")
    st.caption("RandomForest model with MissForest imputation")

    with st.sidebar:
        st.subheader("Model")
        st.write(f"Best model: `{calculator_metadata.get('best_model', model_metadata.get('best_model', 'Model'))}`")
        st.write(f"Threshold: `{float(calculator_metadata.get('best_threshold', 0.5)):.3f}`")
        st.write("Inputs: `" + "`, `".join(calculator_metadata["selected_features"]) + "`")
        st.divider()
        st.caption("For research and clinical review only. Do not use as the sole basis for care decisions.")

    tab_single, tab_batch = st.tabs(["Single prediction", "Batch CSV"])
    with tab_single:
        render_single_prediction(model, calculator_metadata, model_metadata, schema)
    with tab_batch:
        render_batch_prediction(model, calculator_metadata)


if __name__ == "__main__":
    main()
