"""The Gradio tab : builds, is wired, and reports errors to the user."""

import pytest

gr = pytest.importorskip("gradio")

from tts_webui_extension.karafan import main


def test_tab_builds_and_exposes_the_api():
    with gr.Blocks() as demo:
        main.ui()
    config = demo.get_config_file()
    assert any(d.get("api_name") == "karafan" for d in config["dependencies"])
    assert [c["props"].get("label") for c in config["components"] if c["type"] == "audio"] == ["Input", "Vocals", "Music"]


def test_hook_returns_the_extension_record():
    with gr.Blocks():
        record = main.extension__tts_generation_webui()
    assert record["package_name"] == "tts_webui_extension.karafan"
    assert record["extension_type"] == "interface" and record["extension_class"] == "audio-conversion"
    assert record["requirements"].startswith("git+https://github.com/")


def test_no_audio_is_an_error_for_the_user():
    with pytest.raises(gr.Error, match="Upload an audio file"):
        main._separate(None, "Medium", -1)


def test_failures_become_gradio_errors(monkeypatch):
    def boom(*a, **k): raise RuntimeError("model download failed")
    monkeypatch.setattr(main, "separate_file", boom)
    with pytest.raises(gr.Error, match="model download failed"):
        main._separate("x.wav", "Medium", -1)


def test_outputs_for_the_three_components(monkeypatch):
    monkeypatch.setattr(main, "separate_file", lambda *a, **k: {
        "vocals": (44100, "v"), "music": (44100, "m"), "files": {"vocals": "/o/b_vocals.wav", "music": "/o/b_music.wav"}})
    vocals, music, info = main._separate("x.wav", "Fast", 1)
    assert vocals == (44100, "v") and music == (44100, "m") and "/o/b_vocals.wav" in info
