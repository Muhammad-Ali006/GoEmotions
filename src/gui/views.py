from __future__ import annotations

import html

import numpy as np
import pandas as pd
import streamlit as st

from src.config import DEFAULT_THRESHOLD, EKMAN_LABELS, LOCAL_MODELS_DIR
from src.gui import registry
from src.inference import build_results
from src.preprocess import missing_nltk_resources

PAGE_ANALYZER = "Analyzer"
PAGE_RESULTS = "Model Results"
PAGE_BATCH = "Batch CSV"

DEFAULT_TEXT = (
    "I am so happy and grateful, but I also feel sad that it is over."
)

EXAMPLES = {
    "Mixed joy and sadness": DEFAULT_TEXT,
    "Surprise and fear": (
        "Wow, this is more terrifying than a ghost story. "
        "What an amazing twist."
    ),
    "Anger and disgust": (
        "I hate the message that is being pushed, and it is even worse "
        "that it is coming from this guy."
    ),
}


def _esc(value: object) -> str:
    return html.escape(str(value))


def _render_html(markup: str, **_: object) -> None:
    st.html(markup)


@st.cache_resource(show_spinner=False)
def _load_model_cached(model_key: str):
    return registry.load_model(model_key)


def _hero(eyebrow: str, title: str, accent: str, subtitle: str) -> None:
    _render_html(
        f"""
        <div class="hero">
          <div class="eyebrow">{_esc(eyebrow)}</div>
          <h1>{_esc(title)} <span>{_esc(accent)}</span></h1>
          <p>{_esc(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _metric_card(label: str, value: str, note: str) -> str:
    return f"""
    <div class="metric-card">
      <div class="metric-label">{_esc(label)}</div>
      <div class="metric-value">{_esc(value)}</div>
      <div class="metric-note">{_esc(note)}</div>
    </div>
    """


def _chip(label: str, extra_class: str = "") -> str:
    extra = f" {extra_class}" if extra_class else ""
    return f'<span class="chip{extra}">{_esc(label)}</span>'


def _chips(labels: list[str], empty_text: str = "None") -> str:
    if not labels:
        return _chip(empty_text, "ghost")
    return "".join(_chip(label, label) for label in labels)


def _status_rows() -> str:
    rows = []
    for model_key in registry.MODEL_KEYS:
        status = registry.model_status(model_key)
        dot_class = "ready" if status.ready else "missing"
        rows.append(
            f"""
            <div class="status-row">
              <div class="status-dot {dot_class}"></div>
              <div>
                <div class="status-label">{_esc(status.short_label)}</div>
                <div class="status-detail">{_esc(status.detail)}</div>
              </div>
            </div>
            """
        )
    return "".join(rows)


def render_sidebar() -> str:
    with st.sidebar:
        _render_html(
            """
            <div class="sidebar-brand">GoEmotions <span>Studio</span></div>
            <div class="sidebar-kicker">NLP Lab Project</div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigate",
            (PAGE_ANALYZER, PAGE_RESULTS, PAGE_BATCH),
            label_visibility="collapsed",
        )
        _render_html('<div class="sidebar-rule"></div>', unsafe_allow_html=True)
        _render_html(
            '<div class="sidebar-heading">Model artifacts</div>',
            unsafe_allow_html=True,
        )
        _render_html(
            f'<div class="status-list">{_status_rows()}</div>',
            unsafe_allow_html=True,
        )
        _render_html(
            '<div class="sidebar-heading">Artifacts root</div>',
            unsafe_allow_html=True,
        )
        _render_html(
            f'<div class="artifact-path">{_esc(LOCAL_MODELS_DIR)}</div>',
            unsafe_allow_html=True,
        )
        missing = missing_nltk_resources()
        if missing:
            st.warning("NLTK resources missing: " + ", ".join(missing))
        else:
            _render_html(
                """
                <div class="sidebar-heading">Preprocessing</div>
                <div class="small-note">NLTK resources ready</div>
                """,
                unsafe_allow_html=True,
            )
    return page


def _nltk_ready_or_error() -> bool:
    missing = missing_nltk_resources()
    if not missing:
        return True
    st.error("NLTK preprocessing resources are missing: " + ", ".join(missing))
    st.code(
        'python -c "from src.preprocess import ensure_nltk_data; ensure_nltk_data()"',
        language="powershell",
    )
    st.caption("Run that once, then reload the app.")
    return False


def _no_models_state() -> None:
    _render_html(
        f"""
        <div class="empty-state">
          <div class="section-heading">Model artifacts are not in place yet</div>
          <div class="section-copy">
            Run the one-time Kaggle export, download
            <code>lightweight_artifacts.zip</code>, and extract it into:
          </div>
          <div class="artifact-path">{_esc(LOCAL_MODELS_DIR)}</div>
          <div class="section-copy" style="margin-top:0.9rem; margin-bottom:0;">
            Expected folders: <code>embedding_heads/</code>,
            <code>embedding_vectors/</code>, and <code>bert_onnx/</code>,
            plus <code>tfidf_logreg.joblib</code>.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_model_settings(
    prefix: str, ready_keys: list[str]
) -> tuple[str, np.ndarray, str, str]:
    col_model, col_threshold, col_fallback = st.columns([1.45, 1.0, 1.0])
    with col_model:
        model_key = st.selectbox(
            "Model",
            options=ready_keys,
            format_func=lambda key: registry.MODEL_SPECS[key].label,
            key=f"{prefix}_model",
        )
    info = registry.threshold_info(model_key)
    with col_threshold:
        threshold_choice = st.radio(
            "Thresholds",
            ("Tuned (validation)", "Default (0.50)"),
            horizontal=True,
            key=f"{prefix}_thresholds",
        )
    with col_fallback:
        fallback_choice = st.radio(
            "If none pass",
            ("Top-1 fallback", "Allow no emotion"),
            horizontal=True,
            key=f"{prefix}_fallback",
        )

    if threshold_choice.startswith("Tuned"):
        if info.tuned:
            thresholds = info.values
            source_name = info.source.name if info.source else "validation"
            threshold_note = f"Tuned on validation ({source_name})"
        else:
            thresholds = np.full(
                len(EKMAN_LABELS), DEFAULT_THRESHOLD, dtype=float
            )
            threshold_note = "Default 0.50 (tuned thresholds not found)"
            st.warning(
                "Tuned thresholds are not available for this model; "
                "using 0.50 for every emotion."
            )
    else:
        thresholds = np.full(
            len(EKMAN_LABELS), DEFAULT_THRESHOLD, dtype=float
        )
        threshold_note = "Default 0.50"

    fallback = "top1" if fallback_choice == "Top-1 fallback" else "none"
    return model_key, thresholds, threshold_note, fallback


def _probability_rows(
    probabilities: dict[str, float], thresholds: np.ndarray
) -> str:
    rows = []
    ordered = sorted(
        zip(EKMAN_LABELS, thresholds),
        key=lambda item: probabilities.get(item[0], 0.0),
        reverse=True,
    )
    for label, threshold in ordered:
        score = float(probabilities.get(label, 0.0))
        width = max(0.0, min(100.0, score * 100.0))
        marker = max(0.0, min(100.0, float(threshold) * 100.0))
        rows.append(
            f"""
            <div class="prob-row">
              <div class="prob-meta">
                <span class="prob-label">{_esc(label)}</span>
                <span class="prob-value">{score:.3f}</span>
              </div>
              <div class="prob-track">
                <div class="prob-fill {label}" style="width: {width:.1f}%;"></div>
                <div class="threshold-mark" style="left: calc({marker:.1f}% - 1px);"></div>
              </div>
              <div class="prob-threshold">threshold {float(threshold):.2f}</div>
            </div>
            """
        )
    return "".join(rows)


def _render_analysis(stored: dict) -> None:
    result = stored["result"]
    thresholds = np.asarray(stored["thresholds"], dtype=float)
    raw_labels = list(result.get("raw_labels", []))
    final_labels = list(result.get("final_labels", []))
    probabilities = result.get("probabilities", {})
    fallback = stored.get("fallback", "top1")

    fallback_note = ""
    if fallback == "top1" and not raw_labels:
        fallback_note = (
            "No emotion crossed its threshold, so the highest-scoring "
            "emotion was selected by the top-1 fallback."
        )
    elif fallback == "none" and not raw_labels:
        fallback_note = "No emotion crossed its threshold."

    processed = str(result.get("text", "")) or "(empty after preprocessing)"
    note_html = (
        f'<div class="small-note" style="margin-top:0.7rem;">{_esc(fallback_note)}</div>'
        if fallback_note
        else ""
    )

    _render_html(
        f"""
        <div class="result-panel">
          <div class="result-kicker">Final labels</div>
          <div class="chip-row">{_chips(final_labels)}</div>
          <div class="result-kicker">Above threshold</div>
          <div class="chip-row">{_chips(raw_labels)}</div>
          <div class="result-kicker">Processed input</div>
          <div class="processed-box">{_esc(processed)}</div>
          <div class="result-kicker" style="margin-top:1rem;">Label probabilities</div>
          {_probability_rows(probabilities, thresholds)}
          <div class="small-note" style="margin-top:0.8rem;">
            {_esc(stored.get("model_label", "Model"))} ·
            {_esc(stored.get("threshold_note", "Thresholds"))} ·
            {_esc(stored.get("fallback_label", "Top-1 fallback"))}
          </div>
          {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_analyzer() -> None:
    _hero(
        "01 / Analyzer",
        "Read the feeling",
        "between the lines",
        "Score one comment or sentence with any locally available model. "
        "Each emotion is an independent sigmoid decision, so one text can "
        "carry several labels at once.",
    )
    ready_keys = registry.ready_model_keys()
    if not ready_keys:
        _no_models_state()
        return
    if not _nltk_ready_or_error():
        return

    st.session_state.setdefault("analyzer_text", DEFAULT_TEXT)
    _render_html(
        '<div class="small-note" style="margin-bottom:0.35rem;">Try an example</div>',
        unsafe_allow_html=True,
    )
    example_columns = st.columns(len(EXAMPLES))
    for column, (name, example) in zip(
        example_columns, EXAMPLES.items()
    ):
        if column.button(name, key=f"example_{name}", width="stretch"):
            st.session_state["analyzer_text"] = example
            st.rerun()

    text = st.text_area(
        "Text to analyze",
        key="analyzer_text",
        height=130,
        placeholder="Type a comment, review, or sentence...",
    )
    model_key, thresholds, threshold_note, fallback = _render_model_settings(
        "analyzer", ready_keys
    )
    spec = registry.MODEL_SPECS[model_key]
    fallback_label = (
        "Top-1 fallback" if fallback == "top1" else "Allow no emotion"
    )

    if st.button("Analyze text", type="primary", key="analyze_button"):
        raw_text = text.strip()
        if not raw_text:
            st.warning("Enter a comment or sentence first.")
        else:
            try:
                with st.spinner("Scoring text..."):
                    processed = registry.preprocess_texts(
                        model_key, [raw_text]
                    )[0]
                    model = _load_model_cached(model_key)
                    scores = np.asarray(
                        model.predict_scores([processed]), dtype=float
                    )
                    result = build_results(
                        [processed],
                        scores,
                        thresholds,
                        fallback=fallback,
                    )[0]
                st.session_state["analysis_result"] = {
                    "result": result,
                    "thresholds": thresholds.tolist(),
                    "model_key": model_key,
                    "model_label": spec.label,
                    "threshold_note": threshold_note,
                    "fallback": fallback,
                    "fallback_label": fallback_label,
                }
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
                with st.expander("Details"):
                    st.exception(exc)

    stored = st.session_state.get("analysis_result")
    if stored:
        _render_analysis(stored)


def render_results() -> None:
    _hero(
        "02 / Model Results",
        "Five models, one",
        "scoreboard",
        "Compare the final experiment across TF-IDF, static embeddings, and "
        "fine-tuned BERT. Tuned thresholds are chosen on validation and then "
        "reused unchanged on test.",
    )
    try:
        summary = registry.metrics_summary()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    best_test = summary.iloc[0]
    best_validation = float(summary["Validation macro-F1 (tuned)"].max())
    _render_html(
        '<div class="metric-grid">'
        + _metric_card(
            "Best test macro-F1",
            f"{best_test['Test macro-F1 (tuned)']:.3f}",
            str(best_test["Model"]),
        )
        + _metric_card(
            "Best validation macro-F1",
            f"{best_validation:.3f}",
            "Tuned per-label thresholds",
        )
        + _metric_card(
            "Best test micro-F1",
            f"{best_test['Test micro-F1 (tuned)']:.3f}",
            "Tuned per-label thresholds",
        )
        + _metric_card(
            "Models compared",
            str(len(summary)),
            "TF-IDF, Word2Vec, FastText, GloVe, BERT",
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    _render_html(
        '<div class="section-heading">Test macro-F1 by model</div>',
        unsafe_allow_html=True,
    )
    bars = []
    for _, row in summary.iterrows():
        score = float(row["Test macro-F1 (tuned)"])
        width = max(0.0, min(100.0, score * 100.0))
        bars.append(
            f"""
            <div class="bar-row">
              <div class="bar-name">{_esc(row["Model"])}</div>
              <div class="bar-track"><div class="bar-fill" style="width: {width:.1f}%;"></div></div>
              <div class="bar-value">{score:.3f}</div>
            </div>
            """
        )
    _render_html(f'<div class="bar-list">{"".join(bars)}</div>', unsafe_allow_html=True)

    _render_html(
        '<div class="section-heading" style="margin-top:1.8rem;">Detailed comparison</div>',
        unsafe_allow_html=True,
    )
    columns = [
        "Model",
        "Test macro-F1 (tuned)",
        "Test macro-F1 (default)",
        "Validation macro-F1 (tuned)",
        "Test micro-F1 (tuned)",
        "Test subset accuracy (tuned)",
    ]
    display = summary[columns].copy()
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            "Model": st.column_config.TextColumn("Model", width="large"),
            "Test macro-F1 (tuned)": st.column_config.NumberColumn(
                "Test macro-F1 (tuned)", format="%.4f"
            ),
            "Test macro-F1 (default)": st.column_config.NumberColumn(
                "Test macro-F1 (default)", format="%.4f"
            ),
            "Validation macro-F1 (tuned)": st.column_config.NumberColumn(
                "Validation macro-F1 (tuned)", format="%.4f"
            ),
            "Test micro-F1 (tuned)": st.column_config.NumberColumn(
                "Test micro-F1 (tuned)", format="%.4f"
            ),
            "Test subset accuracy (tuned)": st.column_config.NumberColumn(
                "Test subset accuracy (tuned)", format="%.4f"
            ),
        },
    )
    st.caption(
        "Macro-F1 gives every emotion equal weight, including rare ones; "
        "micro-F1 gives every label decision equal weight. "
        "The table shows the final Kaggle experiment. The local TF-IDF "
        "checkpoint uses its own validation-tuned thresholds, so its live "
        "scores can differ slightly."
    )


def _render_batch_result() -> None:
    output = st.session_state.get("batch_output")
    if output is None:
        return
    meta = st.session_state.get("batch_summary", {})
    _render_html(
        '<div class="section-heading" style="margin-top:1.6rem;">Predictions</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"{meta.get('rows', len(output)):,} rows · "
        f"{meta.get('model', 'Model')} · "
        f"{meta.get('thresholds', 'Thresholds')} · "
        f"{meta.get('fallback', 'Top-1 fallback')}"
    )
    st.dataframe(
        output.head(50),
        hide_index=True,
        width="stretch",
    )
    if len(output) > 50:
        st.caption(
            f"Preview shows the first 50 of {len(output):,} rows. "
            "The download contains every row."
        )
    csv_bytes = output.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Download predictions CSV",
        data=csv_bytes,
        file_name="goemotions_predictions.csv",
        mime="text/csv",
        key="batch_download",
    )


def render_batch() -> None:
    _hero(
        "03 / Batch CSV",
        "Score a whole",
        "conversation",
        "Upload a CSV of comments and add predicted labels, threshold labels, "
        "and all seven probabilities. Everything runs locally after the "
        "one-time artifact export.",
    )
    ready_keys = registry.ready_model_keys()
    if not ready_keys:
        _no_models_state()
        return
    if not _nltk_ready_or_error():
        return

    uploaded = st.file_uploader(
        "Upload a CSV file",
        type=["csv"],
        help="Include a column containing the raw comment or sentence text.",
    )
    if uploaded is None:
        _render_html(
            """
            <div class="empty-state">
              <div class="section-heading">No file yet</div>
              <div class="section-copy" style="margin-bottom:0;">
                Upload a CSV with a text column such as <code>text</code>,
                <code>comment</code>, or <code>sentence</code>. The app adds
                prediction columns and keeps your original columns intact.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    try:
        frame = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read the CSV: {exc}")
        return

    if frame.empty:
        st.warning("The CSV has no rows.")
        return

    columns = list(frame.columns)
    preferred = [
        name
        for name in ("text", "clean_text", "bert_text", "comment", "sentence", "content")
        if name in columns
    ]
    default_column = preferred[0] if preferred else columns[0]
    col_text, col_rows = st.columns([1.3, 1.0])
    with col_text:
        text_column = st.selectbox(
            "Text column",
            options=columns,
            index=columns.index(default_column),
            key="batch_text_column",
        )
    with col_rows:
        _render_html(
            f'<div class="metric-card"><div class="metric-label">Rows loaded</div>'
            f'<div class="metric-value">{len(frame):,}</div>'
            f'<div class="metric-note">{_esc(uploaded.name)}</div></div>',
            unsafe_allow_html=True,
        )

    _render_html(
        '<div class="section-heading" style="margin-top:1rem;">Preview</div>',
        unsafe_allow_html=True,
    )
    st.dataframe(
        frame.head(8),
        hide_index=True,
        width="stretch",
    )

    model_key, thresholds, threshold_note, fallback = _render_model_settings(
        "batch", ready_keys
    )
    spec = registry.MODEL_SPECS[model_key]
    fallback_label = (
        "Top-1 fallback" if fallback == "top1" else "Allow no emotion"
    )

    if st.button("Run batch predictions", type="primary", key="batch_run"):
        texts = frame[text_column].fillna("").astype(str).tolist()
        try:
            processed = registry.preprocess_texts(model_key, texts)
            model = _load_model_cached(model_key)
            progress = st.progress(0.0)
            status = st.empty()

            def on_progress(fraction: float) -> None:
                bounded = max(0.0, min(1.0, float(fraction)))
                progress.progress(bounded)
                done = int(round(bounded * len(texts)))
                status.caption(f"Scored {done:,} of {len(texts):,} rows")

            scores = registry.score_texts(
                model_key,
                model,
                processed,
                progress_callback=on_progress,
            )
            progress.empty()
            status.empty()
            results = build_results(
                processed,
                scores,
                thresholds,
                fallback=fallback,
            )
            output = frame.copy()
            output["processed_text"] = processed
            output["predicted_labels"] = [
                ", ".join(item["final_labels"]) for item in results
            ]
            output["threshold_labels"] = [
                ", ".join(item["raw_labels"]) for item in results
            ]
            output["fallback_used"] = [
                bool(fallback == "top1" and not item["raw_labels"])
                for item in results
            ]
            for index, label in enumerate(EKMAN_LABELS):
                output[f"prob_{label}"] = scores[:, index]

            st.session_state["batch_output"] = output
            st.session_state["batch_summary"] = {
                "rows": len(output),
                "model": spec.label,
                "thresholds": threshold_note,
                "fallback": fallback_label,
                "file": uploaded.name,
            }
        except Exception as exc:
            st.error(f"Batch prediction failed: {exc}")
            with st.expander("Details"):
                st.exception(exc)

    _render_batch_result()

