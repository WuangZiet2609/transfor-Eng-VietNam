"""Multi-tab Streamlit web application for English-Vietnamese Neural Machine Translation."""

from __future__ import annotations

import io
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from nmt.app.ui.api_client import NMTAPIClient, NMTAPIError
from nmt.tracking.registry import ExperimentRegistry

DEFAULT_API_URL = os.getenv("NMT_API_BASE_URL", "http://127.0.0.1:8000")
DEFAULT_REGISTRY_PATH = Path("experiments/registry.json")
DECODING_LABELS = {
    "balanced_beam": "Balanced beam search",
    "fast_greedy": "Fast greedy decoding",
    "high_quality_beam": "High-quality beam search",
    "custom": "Custom",
}
RUN_LABELS = {
    "baseline_eval": "Baseline evaluation",
    "full": "Full fine-tuning",
    "lora": "LoRA fine-tuning",
    "eval": "Evaluation",
}


def _build_decoding_controls(prefix: str) -> dict[str, object]:
    with st.expander("Decoding Settings", expanded=False):
        col1, col2, col3 = st.columns(3)
        preset = col1.selectbox(
            "Preset",
            options=list(DECODING_LABELS),
            format_func=DECODING_LABELS.__getitem__,
            key=f"{prefix}_preset",
        )
        num_beams = col2.slider("Beam Size", min_value=1, max_value=8, value=4, key=f"{prefix}_beams")
        max_tokens = col3.slider(
            "Max New Tokens", min_value=32, max_value=512, value=256, step=32, key=f"{prefix}_max_tok"
        )
        col4, col5 = st.columns(2)
        length_penalty = col4.slider(
            "Length Penalty", min_value=0.5, max_value=2.0, value=1.0, step=0.1, key=f"{prefix}_lp"
        )
        no_repeat = col5.slider(
            "No-Repeat N-Gram", min_value=0, max_value=6, value=3, key=f"{prefix}_nrg"
        )
    return {
        "preset": preset,
        "num_beams": num_beams,
        "max_new_tokens": max_tokens,
        "length_penalty": length_penalty,
        "no_repeat_ngram_size": no_repeat,
    }


def main() -> None:
    st.set_page_config(
        page_title="English–Vietnamese NMT Studio",
        page_icon="🌐",
        layout="wide",
    )

    st.title("English–Vietnamese Neural Machine Translation")

    with st.sidebar:
        st.header("Connection")
        api_url = st.text_input("FastAPI Server URL", value=DEFAULT_API_URL)
        client = NMTAPIClient(base_url=api_url)

        model_labels = {"baseline": "Pretrained baseline"}
        default_model = "baseline"
        try:
            health = client.health()
            models_resp = client.list_models()
            model_labels = {
                model["model_key"]: model.get("display_name") or model["model_key"]
                for model in models_resp.get("models", [])
            } or model_labels
            default_model = models_resp.get("default_model_key", next(iter(model_labels)))
            st.success(f"API online ({health.get('device', 'unknown')})")
            loaded = [model_labels.get(key, key) for key in (health.get("loaded_models") or [])]
            st.caption(f"Loaded models: {', '.join(loaded) if loaded else 'None'}")
        except NMTAPIError as exc:
            st.warning(f"API offline: {exc}")

    available_models = list(model_labels)
    default_idx = available_models.index(default_model) if default_model in available_models else 0
    model_selector = {"options": available_models, "format_func": model_labels.__getitem__}
    tab_translate, tab_compare, tab_batch, tab_dashboard = st.tabs(
        ["Translate", "Compare Models", "Batch File Translation", "Experiment Dashboard"]
    )

    # Tab 1: Single / Document Translation
    with tab_translate:
        selected_model = st.selectbox("Translation model", index=default_idx, key="single_model", **model_selector)
        decoding_cfg = _build_decoding_controls("single")

        col_src, col_tgt = st.columns(2)
        with col_src:
            src_text = st.text_area(
                "English Input",
                height=220,
                placeholder="Enter English sentences or multi-paragraph text...",
            )
            translate_clicked = st.button("Translate to Vietnamese", type="primary", use_container_width=True)

        with col_tgt:
            if translate_clicked:
                if not src_text.strip():
                    st.warning("Please enter some English text first.")
                else:
                    with st.spinner("Translating..."):
                        try:
                            res = client.translate(src_text, model_key=selected_model, decoding=decoding_cfg)
                            st.text_area("Vietnamese Translation", value=res["translated_text"], height=220)
                            m1, m2, m3 = st.columns(3)
                            m1.metric("Latency", f"{res['latency_ms']:.1f} ms")
                            m2.metric("Source Tokens", res["num_source_tokens"])
                            m3.metric("Target Tokens", res["num_target_tokens"])
                        except NMTAPIError as exc:
                            st.error(str(exc))
            else:
                st.text_area("Vietnamese Translation", value="", height=220, disabled=True)

    # Tab 2: Side-by-Side Model Comparison
    with tab_compare:
        st.subheader("Side-by-Side Comparison (Baseline vs. Fine-Tuned)")
        c1, c2 = st.columns(2)
        model_a = c1.selectbox("Model A", index=0, key="cmp_model_a", **model_selector)
        second_idx = 1 if len(available_models) > 1 else 0
        model_b = c2.selectbox("Model B", index=second_idx, key="cmp_model_b", **model_selector)
        cmp_decoding = _build_decoding_controls("compare")

        cmp_text = st.text_area(
            "English Passage to Compare",
            height=150,
            placeholder="Paste an English sentence or paragraph to inspect translation differences...",
        )
        if st.button("Compare Translations", type="primary"):
            if not cmp_text.strip():
                st.warning("Please enter English text to compare.")
            else:
                with st.spinner("Running side-by-side inference..."):
                    try:
                        cmp_res = client.compare(
                            cmp_text,
                            model_a=model_a,
                            model_b=model_b,
                            decoding=cmp_decoding,
                        )
                        out_a, out_b = st.columns(2)
                        with out_a:
                            st.subheader(model_labels[model_a])
                            st.text_area(
                                "Output A",
                                value=cmp_res["model_a"]["translated_text"],
                                height=180,
                                key="cmp_out_a",
                            )
                            st.caption(f"Latency: {cmp_res['model_a']['latency_ms']:.1f} ms")
                        with out_b:
                            st.subheader(model_labels[model_b])
                            st.text_area(
                                "Output B",
                                value=cmp_res["model_b"]["translated_text"],
                                height=180,
                                key="cmp_out_b",
                            )
                            st.caption(f"Latency: {cmp_res['model_b']['latency_ms']:.1f} ms")
                    except NMTAPIError as exc:
                        st.error(str(exc))

    # Tab 3: Batch File Translation (.txt / .csv)
    with tab_batch:
        st.subheader("Batch Document Translation")
        batch_model = st.selectbox("Translation model", index=default_idx, key="batch_model", **model_selector)
        batch_beams = st.slider("Beam Size", min_value=1, max_value=8, value=4, key="batch_beams")
        uploaded = st.file_uploader("Upload English `.txt` or `.csv` file", type=["txt", "csv"])
        src_col = st.text_input("CSV Source Column Name (ignored for .txt)", value="src_en")

        if uploaded is not None and st.button("Translate File", type="primary"):
            with st.spinner(f"Translating {uploaded.name}..."):
                try:
                    out_bytes = client.translate_file(
                        filename=uploaded.name,
                        file_bytes=uploaded.getvalue(),
                        model_key=batch_model,
                        src_column=src_col,
                        num_beams=batch_beams,
                    )
                    st.success("File translation complete!")
                    if uploaded.name.lower().endswith(".csv"):
                        preview_df = pd.read_csv(io.BytesIO(out_bytes))
                        st.dataframe(preview_df.head(20), use_container_width=True)
                        dl_name = f"{uploaded.name.rsplit('.', 1)[0]}_vi.csv"
                        mime = "text/csv"
                    else:
                        preview_text = out_bytes.decode("utf-8")
                        st.text_area("Preview (first 20 lines)", value="\n".join(preview_text.splitlines()[:20]), height=200)
                        dl_name = f"{uploaded.name.rsplit('.', 1)[0]}_vi.txt"
                        mime = "text/plain"

                    st.download_button(
                        label=f"Download {dl_name}",
                        data=out_bytes,
                        file_name=dl_name,
                        mime=mime,
                    )
                except NMTAPIError as exc:
                    st.error(str(exc))

    # Tab 4: Experiment & Evaluation Leaderboard Dashboard
    with tab_dashboard:
        st.subheader("Experiment Registry Leaderboard")
        registry = ExperimentRegistry(DEFAULT_REGISTRY_PATH)
        runs = registry.list_runs()
        if not runs:
            st.info("No experiments recorded yet in `experiments/registry.json`.")
        else:
            rows = []
            for run in runs:
                test_res = run.test_metrics.get("test", {})
                rows.append(
                    {
                        "Run ID": run.run_id,
                        "Production": "YES" if run.promoted else "",
                        "Model": run.model_short_name,
                        "Run type": RUN_LABELS.get(run.mode, run.mode),
                        "Dataset": run.dataset_name,
                        "Status": run.status,
                        "Val BLEU": run.val_metrics.get("bleu"),
                        "Test BLEU": test_res.get("bleu"),
                        "Test chrF2++": test_res.get("chrf"),
                        "Test TER": test_res.get("ter"),
                        "p50 Latency (ms)": test_res.get("latency_p50_ms"),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True)


if __name__ == "__main__":
    main()
