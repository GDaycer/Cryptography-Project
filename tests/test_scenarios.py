"""Tests for the scenarios package: each test a-h runs on a short sample and exports its results."""

import dataclasses
import hashlib
import random
from pathlib import Path

import pytest

from core import pipeline
from scenarios import (a_accuracy, b_degradation, c_incorrect_key, d_performance, e_visual_quality,
                       f_capacity, g_histogram, h_key_randomness, samples)  # fmt: skip
from scenarios.base import ScenarioResult
from stego import video_io


@pytest.fixture(scope="module")
def clips(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return samples.ensure(3.0, cache=tmp_path_factory.mktemp("samples"))


def check_export(result: ScenarioResult, tmp_path: Path) -> None:
    paths = result.save(tmp_path)
    assert any(p.suffix == ".csv" for p in paths) and any(p.suffix == ".png" for p in paths)
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
    assert result.verdict and not result.table.empty


def test_samples_are_deterministic_and_complete(clips: dict[str, Path], tmp_path: Path) -> None:
    assert set(clips) == {"MP4", "MKV", "AVI"}
    for path in clips.values():
        info = video_io.probe(path)
        assert (info.width, info.height, info.n_frames, info.has_audio) == (640, 480, 75, True)
    again = samples.ensure(3.0, cache=tmp_path, formats=("AVI",))["AVI"]
    first = next(video_io.read_frames(clips["AVI"]))
    assert (next(video_io.read_frames(again)) == first).all()


def test_a_accuracy(clips: dict[str, Path], tmp_path: Path) -> None:
    result = a_accuracy.run(clips, payloads={"16 B": 16, "max": None})
    assert result.passed and set(result.table["result"]) == {"pass"}
    assert len(result.table) == 3 * 2 * 2
    check_export(result, tmp_path)


def test_a_marks_oversized_payloads(clips: dict[str, Path]) -> None:
    result = a_accuracy.run({"MP4": clips["MP4"]}, pipeline.ROBUST, {"10 KB": 10240}, ciphers=(a_accuracy.Algorithm.AES_256_GCM,))
    assert list(result.table["result"]) == ["too large"]


def test_b_degradation(clips: dict[str, Path], tmp_path: Path) -> None:
    result = b_degradation.run(clips["MP4"], text_bytes=40, crfs=(18,), drop_rates=(0.05,), byte_flips=())
    table = result.table.set_index("condition")
    assert result.passed
    assert table.loc["No degradation", "ber_before_ecc"] == 0 and table.loc["No degradation", "recovered"]
    assert table.loc["H.264 CRF 18", "ber_before_ecc"] > table.loc["H.264 CRF 18", "ber_after_combining"]
    check_export(result, tmp_path)


def test_c_incorrect_key(clips: dict[str, Path], tmp_path: Path) -> None:
    result = c_incorrect_key.run(clips["MP4"], pipeline.STANDARD, runs=1)
    assert result.table["correct"].all()
    failing = result.table[result.table["expected"] == "generic error"]
    assert (failing["output"] == "—").all()
    check_export(result, tmp_path)


def test_near_miss_changes_one_character() -> None:
    assert c_incorrect_key.near_miss("abc") == "abd"


def test_d_performance(tmp_path: Path) -> None:
    result = d_performance.run({"1 KB": 1024, "100 KB": 100 * 1024}, runs=2)
    assert len(result.table) == 2 * 2 * 2  # sizes x ciphers x encrypt/decrypt
    assert (result.table["throughput_MB_per_s"] > 0).all()
    assert "key_derivation" in result.extra_tables
    check_export(result, tmp_path)


def test_e_visual_quality(clips: dict[str, Path], tmp_path: Path) -> None:
    result = e_visual_quality.run(clips["MP4"], text_bytes=60)
    assert result.passed
    assert set(result.table.columns) >= {"frame", "psnr_db", "ssim"} and "ber" not in result.table.columns
    check_export(result, tmp_path)


def test_f_capacity(clips: dict[str, Path], tmp_path: Path) -> None:
    result = f_capacity.run(clips["MP4"], deltas=(26,), fills=(0.5, 1.0))
    assert result.table["decoded"].all()
    assert result.table["fill_actual"].iloc[-1] > 0.95
    assert result.table["psnr_video_db"].iloc[0] > result.table["psnr_video_db"].iloc[-1]
    check_export(result, tmp_path)


def test_g_histogram(clips: dict[str, Path], tmp_path: Path) -> None:
    result = g_histogram.run(clips["MP4"], fill=0.5)
    assert list(result.table["channel"]) == ["Y", "B", "G", "R"]
    assert result.passed is None  # informational: no pass/fail verdict
    assert (result.table["intersection"] > 0.8).all()
    assert not any(c.startswith("baseline") for c in result.table.columns)
    check_export(result, tmp_path)


def test_h_key_randomness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = random.Random(7)  # seeded salts: repeatable, since each check fails random data 1 time in 100
    monkeypatch.setattr(h_key_randomness, "new_salt", lambda: rng.randbytes(16))
    result = h_key_randomness.run(keys=200)  # 51,200 bits
    summary = result.extra_tables["summary"].iloc[0]
    assert summary["bits"] == 51_200 and summary["key_pairs_compared"] == 200 * 199 // 2
    assert result.passed, result.table
    assert list(result.table["property"].unique()) == ["Uniqueness", "Unpredictability", "Randomness"]
    nist_table = result.extra_tables["NIST SP 800-22"]
    skipped = set(nist_table.loc[nist_table["result"] == "skipped", "test"])
    assert "Maurer's universal statistical" in skipped and "Frequency (monobit)" not in skipped
    check_export(result, tmp_path)


def test_h_flags_keys_that_are_not_unique_or_random(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(h_key_randomness, "generate_keys", lambda count, **_: [bytes(range(32))] * count)
    result = h_key_randomness.run(keys=200)
    failed = set(result.table.loc[result.table["result"] == "fail", "property"])
    assert result.passed is False and failed == {"Uniqueness", "Randomness"}


def fast_h(monkeypatch: pytest.MonkeyPatch, avalanche_p: float) -> ScenarioResult:
    """Test h on 200 seeded random keys, SHA-256 in place of Argon2id, one avalanche p-value forced."""
    rng = random.Random(11)
    monkeypatch.setattr(h_key_randomness, "generate_keys", lambda count, **_: [rng.randbytes(32) for _ in range(count)])
    monkeypatch.setattr(h_key_randomness, "derive_all",
                        lambda pairs: [hashlib.sha256(pw.encode() + salt).digest() for pw, salt in pairs])
    real = h_key_randomness.key_tests.avalanche
    forced = {"n": 0}

    def avalanche(name: str, base: bytes, others: list[bytes]):  # noqa: ANN202
        check = real(name, base, others)
        forced["n"] += 1
        return dataclasses.replace(check, p_value=avalanche_p) if forced["n"] == 1 else check

    monkeypatch.setattr(h_key_randomness.key_tests, "avalanche", avalanche)
    return h_key_randomness.run(keys=200)


def test_h_forgives_one_borderline_p_value(monkeypatch: pytest.MonkeyPatch) -> None:
    result = fast_h(monkeypatch, 0.005)
    row = result.table[result.table["check"].str.startswith("One salt bit")].iloc[0]
    assert row["result"] == "pass (chance)" and result.passed, result.table


def test_h_never_forgives_a_tiny_p_value(monkeypatch: pytest.MonkeyPatch) -> None:
    result = fast_h(monkeypatch, 0.00005)
    row = result.table[result.table["check"].str.startswith("One salt bit")].iloc[0]
    assert row["result"] == "fail" and not result.passed
    assert "Unpredictability: FAIL" in result.verdict and "1 below 0.0001" in result.verdict
