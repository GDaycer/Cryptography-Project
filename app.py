"""Streamlit UI for the Secure Video Share System: Encrypt, Decrypt and Tests tabs.

All logic lives in importable modules; this file only handles the UI.
"""

import tempfile
from pathlib import Path

import streamlit as st

from core import pipeline
from crypto.ciphers import Algorithm
from crypto.errors import GENERIC_MESSAGE, DecryptionError
from stego import dct_qim

LEVEL_LABELS = {
    "Robust: survives re-encoding (H.264 up to CRF 23)": pipeline.ROBUST,
    "Standard: much more text, only if the file is shared unchanged": pipeline.STANDARD,
}
DEFAULT_DELTA = int(dct_qim.DEFAULT_DELTA)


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
    upload = st.file_uploader("Video", type=["mp4", "avi"], key="encrypt_upload")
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


st.set_page_config(page_title="Secure Video Share", layout="centered")
st.title("Secure Video Share")
st.caption("Hide a password-encrypted message inside a video.")

tab1, tab2, tab3 = st.tabs(["Encrypt", "Decrypt", "Tests"])
with tab1:
    encrypt_tab()
with tab2:
    decrypt_tab()
with tab3:
    st.info("Not implemented yet (build step 6).")
