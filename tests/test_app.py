"""Smoke tests for the Streamlit UI (app.py) without a browser.

Streamlit's AppTest cannot upload files, so the full encrypt/decrypt flow is
covered by tests/test_pipeline.py and was checked by driving the real app.
"""

from pathlib import Path

import pytest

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
    assert len([b for b in app.button if b.label == "Run"]) == 8  # tests a-h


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


def test_custom_payload_can_be_added_in_test_a() -> None:
    app = run_app()
    payloads = app.multiselect(key="a_payloads")
    assert payloads.value == ["16 B", "1 KB", "10 KB", "max"]
    assert payloads.options[-1] == "Custom"
    assert not [s for s in app.slider if s.key == "a_payloads_slider"]  # hidden until Custom is chosen

    payloads.set_value(["16 B", "Custom"]).run()
    slider = app.slider(key="a_payloads_slider")
    assert slider.min == 1 and slider.max > 1000  # up to the samples' Standard capacity
    slider.set_value(300).run()
    app.button(key="a_payloads_add").click().run()
    assert not app.exception

    payloads = app.multiselect(key="a_payloads")
    assert payloads.value == ["16 B", "300 B"]  # added, and "Custom" closed
    assert "300 B" in payloads.options and payloads.options[-1] == "Custom"
    assert not [s for s in app.slider if s.key == "a_payloads_slider"]


@pytest.mark.parametrize("key, start, minimum, raw, label, value", [
    ("b_crfs", ["18", "23", "28"], 0, 26, "26", 26),
    ("b_drops", ["10%", "50%", "70%"], 1, 15, "15%", 0.15),
    ("b_flips", ["10", "100", "200", "1000"], 1, 50, "50", 50),
    ("d_sizes", ["1 KB", "10 KB", "100 KB", "1 MB", "10 MB"], 1, 256, "256 KB", 256 * 1024),
    ("f_deltas", ["16", "26", "32", "40"], 4, 22, "22", 22),
    ("f_fills", ["10%", "25%", "50%", "75%", "100%"], 1, 60, "60%", 0.6),
])  # fmt: skip
def test_custom_value_can_be_added_in_other_tests(key: str, start: list, minimum: int, raw: int, label: str,
                                                  value: float) -> None:  # fmt: skip
    app = run_app()
    chooser = app.multiselect(key=key)
    assert chooser.value == start and chooser.options[-1] == "Custom"
    chooser.set_value([start[0], "Custom"]).run()
    slider = app.slider(key=f"{key}_slider")
    assert slider.min == minimum
    slider.set_value(raw).run()
    app.button(key=f"{key}_add").click().run()
    assert not app.exception
    assert app.multiselect(key=key).value == [start[0], label]
    assert app.session_state[f"{key}_custom"].get(label, value) == pytest.approx(value)


def test_degradation_defaults_keep_the_older_values_as_options() -> None:
    app = run_app()
    crfs, drops = app.multiselect(key="b_crfs"), app.multiselect(key="b_drops")
    assert crfs.value == ["18", "23", "28"] and "35" in crfs.options
    assert drops.value == ["10%", "50%", "70%"] and {"1%", "5%", "20%"} <= set(drops.options)
    assert app.multiselect(key="b_flips").value == ["10", "100", "200", "1000"]
