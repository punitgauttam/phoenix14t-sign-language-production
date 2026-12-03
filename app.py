"""German-input Streamlit demo for PHOENIX14T SEM-1 Text-to-Gloss."""
from __future__ import annotations

import logging
import os
from datetime import datetime

import streamlit as st

from ui.inference import configured_paths, load_sem1, predict_gloss
from ui.speech import source_speech_controls
from ui.styles import APP_CSS

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
LOGGER = logging.getLogger("phoenix_text_to_gloss_ui")

EXAMPLES = {"morgen wird es sonnig .": "morgen wird es sonnig ."}


@st.cache_resource(show_spinner=False)
def _cached_sem1(config_path: str, checkpoint_path: str, mtime_ns: int, size: int,
                 device_name: str = "auto"):
    # mtime/size are cache inputs so replacing a checkpoint at the same path invalidates the cache.
    del mtime_ns, size
    return load_sem1(config_path, checkpoint_path, device_name)


def _clear_input() -> None:
    st.session_state["german_input"] = ""
    st.session_state.pop("last_prediction", None)


def _record_prediction(german_sentence: str, prediction: dict) -> None:
    history = st.session_state.setdefault("prediction_history", [])
    history.insert(0, {
        "time": datetime.now().strftime("%H:%M:%S"),
        "german": german_sentence,
        "gloss": prediction["gloss_text"],
    })
    del history[5:]


def main() -> None:
    st.set_page_config(page_title="PHOENIX14T German Text-to-Gloss", page_icon="👐", layout="wide")
    st.markdown(APP_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <section class="hero">
          <div class="hero-kicker">Research prototype · PHOENIX14T</div>
          <h1>PHOENIX14T German Text-to-Gloss</h1>
          <p>Enter a German sentence and let SEM-1 predict the corresponding DGS gloss sequence.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='workflow'><span class='workflow-step'>German sentence</span><span class='workflow-arrow'>→</span>"
        "<span class='workflow-step'>SEM-1 Transformer</span><span class='workflow-arrow'>→</span>"
        "<span class='workflow-step'>DGS gloss</span></div>",
        unsafe_allow_html=True,
    )

    config_path, checkpoint_path = configured_paths()
    with st.sidebar:
        st.subheader("Model")
        st.markdown("**SEM-1** · Transformer encoder–decoder")
        st.caption("PHOENIX14T · German text → DGS gloss")
        st.caption("SEM-1 receives the German sentence directly.")
        st.caption("Checkpoint: SEM-1 best-development `best.pt`")
        st.caption("CPU is used when CUDA is unavailable. Administrators can configure `SEM1_CHECKPOINT`.")
        with st.expander("Advanced decoding"):
            beam_width = st.slider("Beam width", min_value=1, max_value=10, value=3)
            length_penalty = st.slider("Length penalty", min_value=0.0, max_value=2.0, value=1.0, step=0.1)
            override_decode_limit = st.checkbox("Set a custom maximum output length", value=False)
            max_decode_tokens = st.slider(
                "Maximum output tokens", min_value=1, max_value=100, value=50,
                disabled=not override_decode_limit,
                help="By default the decoder uses the project's rule: about twice the input-token count.",
            )

    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        st.subheader("1 · Enter a German sentence")
        st.caption(
            "SEM-1 was trained on German text. Use lowercase words and whitespace-separated punctuation "
            "to match its case-sensitive vocabulary. Sentences over 50 source tokens are rejected, not truncated."
        )

        selected_example = st.selectbox(
            "Try an example",
            options=["Choose an example…", *EXAMPLES.keys()],
            label_visibility="collapsed",
            key="example_choice",
        )
        action1, action2 = st.columns([1, 1])
        with action1:
            if st.button("Use example", disabled=selected_example not in EXAMPLES, use_container_width=True):
                st.session_state["german_input"] = EXAMPLES[selected_example]
                st.session_state.pop("last_prediction", None)
        with action2:
            st.button("Clear input", on_click=_clear_input, use_container_width=True)

        st.markdown("**Speech input**")
        st.caption(
            "Recognition language: German (de-DE). Browser recognition may use the browser vendor's speech service. "
            "The app does not receive or store microphone audio."
        )
        voice_event = source_speech_controls(
            source_text=st.session_state.get("german_input", ""),
            language="de-DE",
            key="source_speech_controls",
        )
        if isinstance(voice_event, dict) and voice_event.get("transcript"):
            event_id = voice_event.get("event_id")
            if event_id and event_id != st.session_state.get("last_voice_event"):
                st.session_state["german_input"] = voice_event["transcript"]
                st.session_state["last_voice_event"] = event_id
                st.session_state.pop("last_prediction", None)
                st.success("Recognized sentence inserted. Review or edit it before generating gloss.")

        with st.form("german_input_form", clear_on_submit=False):
            sentence = st.text_area(
                "Enter a German sentence",
                key="german_input",
                height=145,
                placeholder="Beispiel: morgen wird es sonnig .",
                help="Enter German text using the model's source vocabulary conventions.",
            )
            submitted = st.form_submit_button("Generate gloss", type="primary", use_container_width=True)

        if submitted:
            try:
                with st.spinner("Generating DGS gloss from German text…"):
                    if not config_path.is_file():
                        raise FileNotFoundError("SEM-1 configuration is unavailable.")
                    if not checkpoint_path.is_file():
                        raise FileNotFoundError("SEM-1 checkpoint is unavailable.")
                    stat = checkpoint_path.stat()
                    runtime = _cached_sem1(
                        str(config_path), str(checkpoint_path), stat.st_mtime_ns, stat.st_size,
                    )
                    prediction = predict_gloss(
                        runtime,
                        sentence,
                        beam_width=beam_width,
                        length_penalty=length_penalty,
                        max_decode_tokens=max_decode_tokens if override_decode_limit else None,
                    )
                result = {"original_german": prediction["source_text"], "prediction": prediction}
                st.session_state["last_prediction"] = result
                _record_prediction(result["original_german"], prediction)
            except ValueError as exc:
                st.error(str(exc))
            except FileNotFoundError as exc:
                LOGGER.error("SEM-1 resource unavailable: %s", exc)
                st.error("The SEM-1 configuration or checkpoint is unavailable. Check `SEM1_CONFIG` and `SEM1_CHECKPOINT`.")
            except Exception:
                LOGGER.exception("German-to-gloss SEM-1 inference failed")
                st.error("SEM-1 inference failed. Check the local model setup and server logs, then try again.")

    with right:
        st.subheader("2 · Predicted gloss")
        result = st.session_state.get("last_prediction")
        if not result:
            st.info("Your predicted gloss will appear here after you submit a German sentence.")
        else:
            prediction = result["prediction"]
            st.markdown("**Original German input**")
            st.text_area(
                "Original German input result", value=result["original_german"], disabled=True,
                key="result_german", label_visibility="collapsed",
            )
            st.markdown("**Predicted DGS Gloss**")
            if prediction["gloss_text"]:
                st.markdown(
                    "<div class='gloss-box'><div class='gloss-label'>Predicted DGS gloss</div>"
                    f"<div class='gloss-text'>{_escape_html(prediction['gloss_text'])}</div></div>",
                    unsafe_allow_html=True,
                )
                st.code(prediction["gloss_text"], language=None)
            else:
                st.warning("The decoder returned an empty gloss sequence. Try a different German sentence.")
            m1, m2 = st.columns(2)
            m1.metric("Gloss tokens", len(prediction["gloss_tokens"]))
            m2.metric("Decode time", f"{prediction['inference_seconds']:.2f} s")
            st.caption(
                f"SEM-1 best checkpoint · beam {prediction['beam_width']} · length penalty {prediction['length_penalty']:.1f} · "
                f"max output {prediction['max_decode_tokens']} tokens · {prediction['device']}"
            )
            if prediction["unknown_source_tokens"]:
                preview = ", ".join(prediction["unknown_source_tokens"][:8])
                st.warning(
                    f"{len(prediction['unknown_source_tokens'])} German token(s) are outside the SEM-1 source vocabulary "
                    f"and map to `<unk>`: {preview}"
                )
            st.info("Gloss is an intermediate linguistic representation of signs, not written German or direct visual output.")

        st.markdown("### What this output represents")
        st.write("The predicted gloss sequence is a linguistic representation associated with the German input.")

    with st.expander("About this research prototype"):
        st.markdown(
            "This demonstration sends German text directly to SEM-1 for DGS gloss prediction. "
            "It does not generate sign videos or animations."
        )
        st.markdown(
            "<div class='workflow'><span class='workflow-step'>German input</span><span class='workflow-arrow'>→</span>"
            "<span class='workflow-step'>Text-to-Gloss · available</span><span class='workflow-arrow'>→</span>"
            "<span class='workflow-step'>Gloss-to-Sign / animation · future work</span></div>",
            unsafe_allow_html=True,
        )

    history = st.session_state.get("prediction_history", [])
    if history:
        with st.expander("Recent predictions in this session"):
            for row in history:
                st.markdown(f"**{row['time']}** · {row['german']}")
                st.code(row["gloss"], language=None)


def _escape_html(value: str) -> str:
    return (value.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;").replace("'", "&#x27;"))


if __name__ == "__main__":
    main()
