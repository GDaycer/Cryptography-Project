"""Smoke tests for the Streamlit UI (app.py) without a browser.

Streamlit's AppTest cannot upload files, so the full encrypt/decrypt flow is
covered by tests/test_pipeline.py and was checked by driving the real app.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def run_app() -> AppTest:
    app = AppTest.from_file(APP, default_timeout=30)
    app.run()
    assert not app.exception
    return app


def test_app_renders_three_tabs() -> None:
    app = run_app()
    assert [t.label for t in app.tabs] == ["Encrypt", "Decrypt", "Tests"]
    assert [r.label for r in app.radio][:2] == ["Cipher", "Robustness"]
    assert app.radio[0].options == ["AES-256-GCM", "ChaCha20-Poly1305"]
    assert "Video source" in [r.label for r in app.radio]
    assert len([b for b in app.button if b.label == "Run"]) == 7  # tests a-g


def test_encrypt_without_inputs_asks_for_them() -> None:
    app = run_app()
    app.button[0].click().run()  # Encrypt
    assert not app.exception
    assert "Please add a video and a message and a password." in [w.value for w in app.warning]


def test_decrypt_without_inputs_asks_for_them() -> None:
    app = run_app()
    app.button[1].click().run()  # Decrypt
    assert not app.exception
    assert "Please upload a video and enter the password." in [w.value for w in app.warning]
