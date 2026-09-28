"""Smoke test: every package and module in the skeleton imports."""

import importlib

import pytest

MODULES = [
    "core.pipeline",
    "crypto.keygen",
    "crypto.ciphers",
    "crypto.container",
    "stego.dct_qim",
    "stego.ecc",
    "stego.video_io",
    "scenarios.samples",
    "metrics.quality",
    "metrics.histogram",
    "metrics.perf",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    importlib.import_module(name)


def test_ffmpeg_available() -> None:
    import imageio_ffmpeg

    assert imageio_ffmpeg.get_ffmpeg_exe()
