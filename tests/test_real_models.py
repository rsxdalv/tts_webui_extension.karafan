"""
Through the real Gradio app and the real models (about a minute on CPU, ~450 MB download the first time):

    KARAFAN_RUN_SLOW=1 pytest tests/test_real_models.py -s
"""

import os

import numpy as np
import pytest

gr = pytest.importorskip("gradio")
pytestmark = pytest.mark.skipif(os.environ.get("KARAFAN_RUN_SLOW") != "1", reason="set KARAFAN_RUN_SLOW=1")


def test_gradio_call_separates_a_mixture(tmp_path, monkeypatch):
    import soundfile as sf
    from gradio_client import Client, handle_file

    librosa = pytest.importorskip("librosa")
    from tts_webui_extension.karafan import main

    speech, _ = librosa.load(librosa.example("libri1"), sr=44100, mono=True, duration=6)
    music, _ = librosa.load(librosa.example("vibeace"), sr=44100, mono=True, offset=20, duration=6)
    n = min(len(speech), len(music))
    music = music[:n] * np.sqrt((speech[:n] ** 2).mean() / (music[:n] ** 2).mean())
    mix = tmp_path / "mix.wav"
    sf.write(mix, speech[:n] + music, 44100)

    monkeypatch.chdir(tmp_path)  # "outputs/" is written relative to the working directory
    with gr.Blocks() as demo:
        main.ui()
    _, url, _ = demo.launch(prevent_thread_lock=True, quiet=True)
    try:
        vocals_path, music_path, info = Client(url).predict(handle_file(str(mix)), "Fastest", -1, api_name="/karafan")
    finally:
        demo.close()

    v, sr = sf.read(vocals_path);  m, _ = sf.read(music_path)
    assert sr == 44100 and len(v) == len(m) == n
    # the vocals output must be much closer to the speech than to the music
    def corr(a, b): return abs(np.corrcoef(a[:, 0], b)[0, 1])
    assert corr(v, speech[:n]) > 0.8 > corr(v, music) and corr(m, music) > 0.8 > corr(m, speech[:n])
    assert os.listdir(tmp_path / "outputs") and "_vocals.wav" in info
