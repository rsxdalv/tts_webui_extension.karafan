# TTS WebUI extension: KaraFan

Separates a song into **vocals** and **music** inside [TTS WebUI](https://github.com/rsxdalv/TTS-WebUI), with
[KaraFan](https://github.com/Captain-FLAM/KaraFan) (MDX23C / UVR models, MIT). Made for pulling clean vocals out of songs
(training data): see issue [#596](https://github.com/rsxdalv/TTS-WebUI/issues/596).

It is a thin wrapper: the separation itself is `karafan.api.separate_audio` from
[rsxdalv/tts-webui.KaraFan](https://github.com/rsxdalv/tts-webui.KaraFan).

## Use

Upload an audio file, pick **Quality** (KaraFan's speed setting; `Medium` is the GUI default) and **Recipe**
(the default is one MDX23C pass; the presets add the clean-up models of KaraFan), click **Separate**.

- Results are shown, and saved as 16 bit WAV in `outputs/<date>__karafan__<name>/` (`..._vocals.wav`, `..._music.wav`).
- The first run downloads the model (~450 MB for the default) into `data/models/karafan`. Presets download more
  (ONNX models of 30-60 MB each).
- A GPU is strongly recommended. On CPU, 20 s of audio at `Fastest` took ~45-60 s (4 cores).
- Output is 44.1 kHz stereo whatever the input.

## Install

In the catalog (`extensions.external.json`, or the app's `extensions.json`):

```json
{
  "package_name": "tts_webui_extension.karafan",
  "name": "KaraFan",
  "requirements": "git+https://github.com/rsxdalv/tts_webui_extension.karafan@main",
  "description": "KaraFan separates a song into vocals and music (clean vocals for training data)",
  "extension_type": "interface",
  "extension_class": "audio-conversion",
  "author": "Captain FLAM & Jarredou",
  "extension_author": "rsxdalv",
  "license": "MIT",
  "website": "https://github.com/Captain-FLAM/KaraFan",
  "extension_website": "https://github.com/rsxdalv/tts_webui_extension.karafan",
  "extension_platform_version": "0.0.1",
  "proxy": "native"
}
```

`torch` is deliberately not a dependency of this package: the app installs the CUDA build in the extension's environment.

## Develop

```bash
pip install "gradio==5.49.1" -e ".[test]"
pytest                                   # fast: KaraFan is replaced, the tab is built with Gradio
KARAFAN_RUN_SLOW=1 pytest tests/test_real_models.py -s   # real models through a real Gradio server
python -m tts_webui_extension.karafan.main               # the tab on http://127.0.0.1:7771
```
