"""
The logic of the extension, without any UI : one audio file in, vocals + music out (and saved).

Importing this module is cheap : karafan (torch, onnxruntime) is imported when the first song is processed.
"""

import os
import re
from datetime import datetime
from typing import Callable, Dict, Optional

import numpy as np

OUTPUT_ROOT = "outputs"  # same folder as the other extensions of TTS WebUI

# What the "Quality" menu offers : (label, KaraFan "speed" setting). Slower = better, see the KaraFan README.
SPEEDS = [
    ("Fastest (1 pass, for testing)", "Fastest"),
    ("Fast", "Fast"),
    ("Medium (default)", "Medium"),
    ("Slow", "Slow"),
    ("Slowest (hours on a long song)", "Slowest"),
]

# What the "Recipe" menu offers : (label, KaraFan preset, -1 = none). The models are KaraFan's, see its settings.
RECIPES = [
    ("Default - MDX23C vocals (single model)", -1),
    ("Preset 0 - remove the music first, then extract the vocals", 0),
    ("Preset 1 - cleaner vocals (removes music bleeding from the vocals)", 1),
    ("Preset 2 - cleaner music (puts vocal bleeding back into the vocals)", 2),
    ("Preset 3 - presets 1 + 2", 3),
    ("Preset 4 - two vocal models + clean-up (slowest)", 4),
]


def models_dir() -> str:
    """
    Models (~450 MB for the default) live with the other models of TTS WebUI : data/models/karafan.
    Outside of TTS WebUI : KARAFAN_MODELS_DIR, or KaraFan's own cache folder.
    """
    if os.environ.get("KARAFAN_MODELS_DIR"):
        return os.environ["KARAFAN_MODELS_DIR"]
    try:
        from tts_webui.utils.get_path_from_root import get_path_from_root

        return get_path_from_root("data", "models", "karafan")
    except ImportError:
        from karafan.api import default_models_dir

        return default_models_dir()


def _title(path: str) -> str:
    name = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"[^\w\-. ]+", "_", name).strip(" .")[:60] or "audio"


def to_int16(audio: np.ndarray) -> np.ndarray:
    """(2, samples) float -> (samples, 2) int16, what gr.Audio(type="numpy") and WAV files take. Clips instead of wrapping."""
    return (np.clip(audio, -1.0, 1.0).T * 32767.0).astype(np.int16)


def save_stems(result: Dict, name: str, output_root: str = OUTPUT_ROOT, now: Optional[datetime] = None) -> Dict[str, str]:
    """Write <root>/<date>__karafan__<name>/<same>_vocals.wav and _music.wav (16 bit WAV). Returns the paths."""
    import soundfile as sf

    now = now or datetime.now()
    base = f"{now:%Y-%m-%d_%H-%M-%S}__karafan__{name}"
    folder = os.path.join(output_root, base)
    os.makedirs(folder, exist_ok=True)

    paths = {}
    for stem in ("vocals", "music"):
        paths[stem] = os.path.join(folder, f"{base}_{stem}.wav")
        sf.write(paths[stem], to_int16(result[stem]), result["sample_rate"], subtype="PCM_16")
    return paths


def separate_file(
    audio_path: Optional[str],
    speed: str = "Medium",
    preset: Optional[int] = None,   # 0 to 4, or None / -1 for KaraFan's default recipe
    save: bool = True,
    output_root: str = OUTPUT_ROOT,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> Dict:
    """
    Separate one file.

    Returns {"vocals": (sample_rate, int16 array (samples, 2)), "music": (...), "files": {"vocals": path, "music": path}
    (empty when save=False)} : the audio entries are what a gradio Audio(type="numpy") takes.
    """
    if not audio_path:
        raise ValueError("Upload an audio file first.")
    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if speed not in [s for _, s in SPEEDS]:
        raise ValueError(f"Unknown quality '{speed}'")

    if preset is not None and preset < 0:
        preset = None

    from karafan.api import separate_audio  # heavy import (torch), done late

    result = separate_audio(
        audio_path,
        config={"OPTIONS": {"speed": speed}},
        preset=preset,
        models_dir=models_dir(),
        progress=progress,
    )

    files = save_stems(result, _title(audio_path), output_root) if save else {}

    return {
        "vocals": (result["sample_rate"], to_int16(result["vocals"])),
        "music": (result["sample_rate"], to_int16(result["music"])),
        "files": files,
    }
