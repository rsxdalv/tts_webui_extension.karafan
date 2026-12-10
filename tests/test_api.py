"""The extension's logic, with KaraFan itself replaced (its own tests run the real models)."""

import os
from datetime import datetime

import numpy as np
import pytest
import soundfile as sf

import karafan.api
from tts_webui_extension.karafan import api

SR = 44100


@pytest.fixture
def fake_karafan(monkeypatch, tmp_path):
    calls = []

    def fake_separate_audio(path, sample_rate=SR, config=None, *, preset=None, models_dir=None, progress=None):
        calls.append({"path": path, "config": config, "preset": preset, "models_dir": models_dir})
        t = np.arange(SR) / SR
        tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        loud = 3 * tone                                         # > 1.0 : must be clipped, not wrapped
        return {"vocals": np.stack([loud, tone]), "music": np.stack([tone, -tone]), "normalized": np.stack([tone, tone]),
                "sample_rate": SR}

    monkeypatch.setattr(karafan.api, "separate_audio", fake_separate_audio)
    monkeypatch.setenv("KARAFAN_MODELS_DIR", str(tmp_path / "models"))
    song = tmp_path / "My Song: live?.mp3"
    song.write_bytes(b"x")
    return calls, str(song)


def test_returns_gradio_audio_tuples_and_saves_two_wavs(fake_karafan, tmp_path):
    calls, song = fake_karafan
    out = tmp_path / "outputs"
    result = api.separate_file(song, output_root=str(out))

    for stem in ("vocals", "music"):
        sr, audio = result[stem]
        assert sr == SR and audio.dtype == np.int16 and audio.shape == (SR, 2)  # (samples, channels)

    folder, = os.listdir(out)
    assert folder.endswith("__karafan__My Song_ live_")      # characters that are not allowed in paths are replaced
    assert sorted(os.listdir(out / folder)) == [f"{folder}_music.wav", f"{folder}_vocals.wav"]
    assert result["files"]["vocals"] == str(out / folder / f"{folder}_vocals.wav")

    data, sr = sf.read(result["files"]["vocals"], dtype="int16")
    assert sr == SR and data.shape == (SR, 2)
    np.testing.assert_array_equal(data, result["vocals"][1])  # what is shown is what is saved


def test_options_reach_karafan(fake_karafan, tmp_path):
    calls, song = fake_karafan
    api.separate_file(song, speed="Fast", preset=3, output_root=str(tmp_path / "o"))
    api.separate_file(song, preset=-1, save=False)
    assert calls[0]["config"] == {"OPTIONS": {"speed": "Fast"}} and calls[0]["preset"] == 3
    assert calls[1]["preset"] is None                                  # -1 = the menu's "default recipe"
    assert calls[0]["models_dir"] == str(tmp_path / "models")


def test_save_false_writes_nothing(fake_karafan, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = api.separate_file(fake_karafan[1], save=False)
    assert result["files"] == {} and not os.path.exists(tmp_path / "outputs")


def test_loud_audio_is_clipped_not_wrapped():
    audio = np.array([[3.0, -3.0, 0.5], [0.0, 0.0, 0.0]], dtype=np.float32)
    out = api.to_int16(audio)
    assert out[:, 0].tolist() == [32767, -32767, 16383]


@pytest.mark.parametrize("bad, error", [(None, ValueError), ("", ValueError), ("/nope/x.wav", FileNotFoundError)])
def test_bad_input(bad, error):
    with pytest.raises(error):
        api.separate_file(bad)


def test_bad_speed(fake_karafan):
    with pytest.raises(ValueError, match="Unknown quality"):
        api.separate_file(fake_karafan[1], speed="Warp")


def test_models_dir_prefers_env_then_host_then_karafan(monkeypatch, tmp_path):
    monkeypatch.setenv("KARAFAN_MODELS_DIR", "/env/dir")
    assert api.models_dir() == "/env/dir"
    monkeypatch.delenv("KARAFAN_MODELS_DIR")
    path = api.models_dir().replace("\\", "/")
    assert path.endswith("data/models/karafan") or path.endswith("karafan/models")


def test_menus_match_what_karafan_accepts():
    from karafan.App import settings

    assert [s for _, s in api.SPEEDS] == settings.Options["Speed"]
    assert [r for _, r in api.RECIPES if r >= 0] == list(range(len(settings.Presets)))
