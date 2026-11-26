"""Streamlit UI for the Secure Video Share System: Encrypt, Decrypt and Tests tabs.

All logic lives in importable modules; this file only handles the UI.
"""

import tempfile
from pathlib import Path

import streamlit as st

from core import pipeline
from crypto.ciphers import Algorithm
from crypto.errors import GENERIC_MESSAGE, DecryptionError
from scenarios import (a_accuracy, b_degradation, c_incorrect_key, d_performance, e_visual_quality,
                       f_capacity, g_histogram, h_key_randomness, samples)  # fmt: skip
from scenarios.base import ScenarioResult
from stego import dct_qim

LEVEL_LABELS = {
    "Robust: survives re-encoding (H.264 up to CRF 23)": pipeline.ROBUST,
    "Standard: much more text, only if the file is shared unchanged": pipeline.STANDARD,
}
DEFAULT_DELTA = int(dct_qim.DEFAULT_DELTA)
CUSTOM = "Custom"


def work_dir() -> Path:
    """A temporary folder for this browser session's uploads and outputs."""
    if "work_dir" not in st.session_state:
        st.session_state.work_dir = tempfile.mkdtemp(prefix="svs_")
    return Path(st.session_state.work_dir)


def save_upload(upload) -> Path:  # noqa: ANN001 - Streamlit UploadedFile
    """Write an uploaded file to disk once and return its path."""
    path = work_dir() / f"{upload.file_id}{Path(upload.name).suffix.lower()}"
    if not path.exists():
        path.write_bytes(upload.getbuffer())
    return path


def forget_if_new_file(upload, tab: str, keys: list[str]) -> None:  # noqa: ANN001
    """Clear a tab's previous result when a different file is uploaded."""
    file_id = upload.file_id if upload is not None else None
    if st.session_state.get(f"{tab}_file") != file_id:
        st.session_state[f"{tab}_file"] = file_id
        for key in keys:
            st.session_state.pop(key, None)


@st.cache_data(show_spinner="Measuring capacity...")
def capacity(path: str, level_id: int) -> int:
    """Maximum text length in bytes for this video and level (cached per file)."""
    return pipeline.max_text_bytes(path, pipeline.LEVELS[level_id])


def progress_callback(bar):  # noqa: ANN001, ANN201 - Streamlit progress element
    """Adapt a Streamlit progress bar to the pipeline's progress(fraction, stage) callback."""
    return lambda fraction, stage: bar.progress(min(max(fraction, 0.0), 1.0), text=stage)


def encrypt_tab() -> None:
    """Tab 1: hide an encrypted message in a video."""
    algorithm = st.radio("Cipher", list(Algorithm), format_func=lambda a: a.label, horizontal=True)
    level = LEVEL_LABELS[st.radio("Robustness", list(LEVEL_LABELS))]
    upload = st.file_uploader("Video", type=["mp4", "mkv", "avi"], key="encrypt_upload")
    forget_if_new_file(upload, "encrypt", ["encrypt_result"])

    limit = None
    if upload is not None:
        limit = capacity(str(save_upload(upload)), level.id)
        if limit == 0:
            st.warning(f"This video's resolution is too small for the {level.name} level. "
                       "Use at least 480×360, or choose Standard.")  # fmt: skip
        else:
            st.info(f"This video holds up to **{limit:,} bytes** of text at the {level.name} level "
                    "(about as many characters of plain English; text usually compresses, "
                    "so somewhat more may fit).")  # fmt: skip

    # A form submits every field together with the button. Outside a form,
    # Streamlit commits a typed value only on Enter or blur, which can swallow
    # the first click.
    with st.form("encrypt_form", border=False):
        text = st.text_area("Secret message", height=150)
        password = st.text_input("Password", type="password")
        with st.expander("Advanced"):
            delta = st.slider("Embedding strength Δ", pipeline.MIN_DELTA, pipeline.MAX_DELTA,
                              DEFAULT_DELTA, help="Higher survives compression better but changes "
                              "the picture more. The decoder detects it automatically.")  # fmt: skip
        submitted = st.form_submit_button("Encrypt", type="primary")

    if submitted:
        missing = [name for name, value in [("a video", upload), ("a message", text),
                                            ("a password", password)] if not value]  # fmt: skip
        if missing:
            st.warning(f"Please add {' and '.join(missing)}.")
        elif limit:
            if len(text.encode("utf-8")) > limit:
                st.caption("The message is longer than the guaranteed capacity; trying anyway.")
            bar = st.progress(0.0, text="Starting")
            try:
                st.session_state.encrypt_result = pipeline.encode(
                    save_upload(upload), text, password, algorithm,
                    output=work_dir() / f"{Path(upload.name).stem}_stego.avi",
                    level=level, delta=delta, progress=progress_callback(bar))
            except ValueError as exc:
                st.session_state.pop("encrypt_result", None)
                st.error(str(exc))
            bar.empty()

    result = st.session_state.get("encrypt_result")
    if result is not None:
        st.success(f"Message hidden with {result.algorithm.label} ({result.level.name} level).")
        cols = st.columns(4)
        cols[0].metric("Encryption", f"{result.crypto_seconds:.2f} s")
        cols[1].metric("Embedding", f"{result.embed_seconds:.1f} s")
        cols[2].metric("PSNR", f"{result.psnr_db:.1f} dB")
        cols[3].metric("Frames changed", f"{result.frames_modified} / {result.frames_total}")
        size_mb = result.output.stat().st_size / 1e6
        with open(result.output, "rb") as data:
            st.download_button(f"Download stego video ({size_mb:.0f} MB, .avi)", data,
                               file_name=result.output.name, mime="video/x-msvideo")  # fmt: skip


def decrypt_tab() -> None:
    """Tab 2: recover the message from a stego video."""
    with st.form("decrypt_form", border=False):
        upload = st.file_uploader("Stego video", type=["avi", "mp4", "mkv"], key="decrypt_upload",
                                  help="The .avi from the Encrypt tab, or a re-encoded copy.")  # fmt: skip
        password = st.text_input("Password", type="password", key="decrypt_password")
        st.caption("The cipher and settings are read from the video, so there is nothing else to choose.")
        submitted = st.form_submit_button("Decrypt", type="primary")

    forget_if_new_file(upload, "decrypt", ["decrypted", "decrypt_failed"])
    if submitted:
        if not (upload and password):
            st.warning("Please upload a video and enter the password.")
            return
        bar = st.progress(0.0, text="Starting")
        try:
            st.session_state.decrypted = pipeline.decode(save_upload(upload), password,
                                                         progress=progress_callback(bar))  # fmt: skip
            st.session_state.decrypt_failed = False
        except DecryptionError:
            st.session_state.decrypted = None
            st.session_state.decrypt_failed = True
        bar.empty()

    if st.session_state.get("decrypt_failed"):
        st.error(GENERIC_MESSAGE)
    elif st.session_state.get("decrypted") is not None:
        st.success("Message recovered.")
        st.code(st.session_state.decrypted, language=None, wrap_lines=True)


def level_choice(key: str, default: str = "Robust"):  # noqa: ANN201
    """A compact Robust/Standard selector."""
    name = st.radio("Robustness level", ["Robust", "Standard"], horizontal=True, key=key,
                    index=["Robust", "Standard"].index(default))  # fmt: skip
    return pipeline.ROBUST if name == "Robust" else pipeline.STANDARD


def test_videos() -> dict[str, Path] | None:
    """The videos the tests run on: the built-in samples or an upload."""
    source = st.radio("Video source", ["Built-in samples (MP4, MKV, AVI; 10 s, 640×480)", "Upload a video"],
                      horizontal=True)  # fmt: skip
    if source.startswith("Built-in"):
        with st.spinner("Preparing the sample clips (first time only)..."):
            return samples.ensure(10.0)
    upload = st.file_uploader("Video for the tests", type=["mp4", "avi", "mkv"], key="tests_upload")
    if upload is None:
        st.info("Upload a video to run the tests on it.")
        return None
    return {Path(upload.name).suffix.lstrip(".").upper() or "Video": save_upload(upload)}


def show_result(result: ScenarioResult) -> None:
    """Verdict, tables and charts of a finished test; the files are saved to results/."""
    {True: st.success, False: st.error, None: st.info}[result.passed](result.verdict)
    st.dataframe(result.table, hide_index=True, width="stretch")
    for name, table in result.extra_tables.items():
        st.caption(name if name[:1].isupper() else name.replace("_", " ").capitalize())
        st.dataframe(table, hide_index=True, width="stretch")
    for fig in result.figures.values():
        st.pyplot(fig, clear_figure=False)
    result.save()  # CSV and PNG files go to results/


def _add_custom(key: str, presets: dict, fmt, to_value) -> None:  # noqa: ANN001
    """Add button callback: turn the slider value into a selected option and close the slider."""
    raw = st.session_state[f"{key}_slider"]
    label = fmt(raw)
    if label not in presets:
        st.session_state[f"{key}_custom"][label] = to_value(raw)
    chosen = [c for c in st.session_state[key] if c != CUSTOM]
    st.session_state[key] = chosen + ([label] if label not in chosen else [])


def values_with_custom(key: str, label: str, presets: dict, fmt, slider: dict,  # noqa: ANN001
                       to_value=lambda x: x, default: list | None = None) -> dict:  # noqa: ANN001
    """A multiselect of preset test values plus a "Custom" option.

    Choosing "Custom" shows a slider (``slider`` holds its st.slider arguments)
    and an Add button; the added value becomes a selected option labelled
    ``fmt(slider value)``, with ``to_value(slider value)`` as its value, and
    stays in the list. Returns the selected {label: value}.
    """
    custom = st.session_state.setdefault(f"{key}_custom", {})
    st.session_state.setdefault(key, list(presets) if default is None else default)
    options = list(presets) + [c for c in custom if c not in presets] + [CUSTOM]
    chosen = st.multiselect(label, options, key=key)
    if CUSTOM in chosen:
        left, right = st.columns([5, 1], vertical_alignment="bottom")
        left.slider(f"Custom {label[0].lower()}{label[1:]}", key=f"{key}_slider", **slider)
        right.button("Add", key=f"{key}_add", on_click=_add_custom, args=(key, presets, fmt, to_value),
                     width="stretch")  # fmt: skip
    values = {**presets, **custom}
    return {c: values[c] for c in chosen if c != CUSTOM}


def by_value(chosen: dict) -> dict:
    """The selected {label: value} in ascending order of value."""
    return dict(sorted(chosen.items(), key=lambda item: item[1]))


def _kb_label(kb: int) -> str:
    return f"{kb // 1024} MB" if kb % 1024 == 0 else f"{kb} KB"


def run_test(key: str, runner) -> None:  # noqa: ANN001
    """A Run button that executes ``runner(progress)`` and keeps the result in the session."""
    if st.button("Run", key=f"run_{key}", type="primary"):
        bar = st.progress(0.0, text="Starting")
        try:
            st.session_state[f"result_{key}"] = runner(progress_callback(bar))
        except ValueError as exc:
            st.error(str(exc))
        bar.empty()
    if (result := st.session_state.get(f"result_{key}")) is not None:
        show_result(result)


def tests_tab() -> None:
    """Tab 3: the eight test scenarios, with results exported as CSV and PNG."""
    videos = test_videos()
    if videos is None:
        return
    video = videos.get("MP4", next(iter(videos.values())))

    with st.expander("a. Accuracy: payload sizes × formats × ciphers"):
        level = level_choice("a_level", "Standard")
        fits = min(capacity(str(v), level.id) for v in videos.values())
        payloads = values_with_custom("a_payloads", "Payloads", a_accuracy.PAYLOADS, lambda n: f"{n:,} B",
                                      {"min_value": 1, "max_value": max(fits, 1), "value": min(512, max(fits, 1)),
                                       "format": "%d bytes",
                                       "help": f"Up to {fits:,} bytes of text fit at the {level.name} level."})  # fmt: skip
        run_test("a", lambda prog: a_accuracy.run(videos, level, payloads, progress=prog))

    with st.expander("b. Degradation: re-encoding, frame loss, file damage"):
        level = level_choice("b_level")
        crfs = by_value(values_with_custom(
            "b_crfs", "H.264 CRF", {str(c): c for c in b_degradation.CRF_OPTIONS}, str,
            {"min_value": 0, "max_value": 51, "value": 26, "format": "CRF %d",
             "help": "0 is lossless, 23 is the x264 default, 51 is the strongest compression."},
            default=[str(c) for c in b_degradation.CRFS]))  # fmt: skip
        drops = by_value(values_with_custom(
            "b_drops", "Frames dropped", {f"{r:.0%}": r for r in b_degradation.DROP_OPTIONS}, lambda v: f"{v}%",
            {"min_value": 1, "max_value": 90, "value": 15, "format": "%d%%"}, to_value=lambda v: v / 100,
            default=[f"{r:.0%}" for r in b_degradation.DROP_RATES]))  # fmt: skip
        flips = by_value(values_with_custom(
            "b_flips", "Bytes flipped", {str(n): n for n in b_degradation.FLIP_OPTIONS}, str,
            {"min_value": 1, "max_value": 10_000, "value": 50, "format": "%d bytes"}))  # fmt: skip
        text_bytes = st.number_input("Message length (bytes)", 16, 5000, 300, key="b_bytes")
        run_test("b", lambda prog: b_degradation.run(video, level, int(text_bytes), tuple(crfs.values()),
                                                     tuple(drops.values()), tuple(flips.values()),
                                                     progress=prog))  # fmt: skip

    with st.expander("c. Incorrect key: wrong passwords and tampering"):
        level = level_choice("c_level")
        runs = st.slider("Runs per case", 1, 5, 3, key="c_runs")
        run_test("c", lambda prog: c_incorrect_key.run(video, level, runs, progress=prog))

    with st.expander("d. Performance: AES-256-GCM vs ChaCha20-Poly1305 (crypto only)"):
        sizes = by_value(values_with_custom(
            "d_sizes", "Payload sizes", d_performance.SIZES, _kb_label,
            {"min_value": 1, "max_value": 50 * 1024, "value": 256, "format": "%d KB"},
            to_value=lambda kb: kb * 1024))  # fmt: skip
        runs = st.slider("Runs", 1, 10, 5, key="d_runs")
        run_test("d", lambda prog: d_performance.run(sizes, runs, progress=prog))

    with st.expander("e. Visual quality: PSNR, SSIM, BER per frame"):
        level = level_choice("e_level")
        text_bytes = st.number_input("Message length (bytes)", 16, 100_000, 500, key="e_bytes")
        run_test("e", lambda prog: e_visual_quality.run(video, level, int(text_bytes), progress=prog))

    with st.expander("f. Capacity: payload fill × Δ"):
        level = level_choice("f_level")
        deltas = by_value(values_with_custom(
            "f_deltas", "Δ values", {str(d): d for d in (8, 12, 16, 20, 26, 32, 40, 48)}, str,
            {"min_value": pipeline.MIN_DELTA, "max_value": pipeline.MAX_DELTA, "value": 26, "format": "Δ = %d"},
            default=[str(d) for d in f_capacity.DELTAS]))  # fmt: skip
        fills = by_value(values_with_custom(
            "f_fills", "Payload fill", {f"{f:.0%}": f for f in f_capacity.FILLS}, lambda v: f"{v}%",
            {"min_value": 1, "max_value": 100, "value": 60, "format": "%d%%"}, to_value=lambda v: v / 100))  # fmt: skip
        run_test("f", lambda prog: f_capacity.run(video, level, tuple(deltas.values()), tuple(fills.values()),
                                                  progress=prog))  # fmt: skip

    with st.expander("g. Histogram: original vs stego"):
        level = level_choice("g_level")
        fill = st.slider("Payload fill", 0.1, 1.0, 1.0, 0.05, key="g_fill")
        run_test("g", lambda prog: g_histogram.run(video, level, fill, progress=prog))

    with st.expander("h. Generated keys: uniqueness, unpredictability, randomness (NIST SP 800-22)"):
        st.caption("Argon2id keys from one password with fresh random salts, as encryption makes them. "
                   "Uniqueness: no repeats, and key pairs differ in about half their bits. "
                   "Unpredictability: one salt bit or password character changed alters about half the key bits. "
                   "Randomness: NIST's 15 statistical tests.")  # fmt: skip
        keys = st.slider("Keys to generate", 100, 4_000, h_key_randomness.KEYS, 100, key="h_keys",
                         help=f"Each key is 256 bits and takes about 0.05 s. Four tests need 1,000,000 bits "
                              f"({h_key_randomness.FULL_KEYS:,} keys); with fewer they are skipped.")  # fmt: skip
        st.caption(f"{keys * 256:,} bits")
        run_test("h", lambda prog: h_key_randomness.run(keys, progress=prog))


st.set_page_config(page_title="Secure Video Share", layout="centered")
st.title("Secure Video Share")
st.caption("Hide a password-encrypted message inside a video.")

tab1, tab2, tab3 = st.tabs(["Encrypt", "Decrypt", "Tests"])
with tab1:
    encrypt_tab()
with tab2:
    decrypt_tab()
with tab3:
    tests_tab()
