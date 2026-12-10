import gradio as gr

from tts_webui_extension.karafan.api import RECIPES, SPEEDS, separate_file


def _separate(audio, speed, recipe):
    if not audio:
        raise gr.Error("Upload an audio file first.")
    try:
        result = separate_file(audio, speed=speed, preset=recipe)
    except gr.Error:
        raise
    except Exception as e:  # the message of KaraFanError / ValueError is meant for people
        raise gr.Error(f"{type(e).__name__}: {e}") from e

    saved = result["files"]["vocals"].rsplit("_vocals.wav", 1)[0] if result["files"] else ""
    return result["vocals"], result["music"], f"Saved: {saved}_vocals.wav / _music.wav"


def ui():
    gr.Markdown(
        """
    # KaraFan
    Separates a song into **vocals** and **music**, with the KaraFan recipe over MDX23C / UVR models.
    Good for getting clean vocals out of songs (for example for training data).

    Upload your audio, choose the quality, and click "Separate". The first run downloads the model (~450 MB).
    A GPU is strongly recommended: on CPU expect several times the length of the song.
    Results are saved in `outputs/<date>__karafan__<name>/`.
    """
    )
    with gr.Row(equal_height=False):
        with gr.Column():
            karafan_input = gr.Audio(label="Input", type="filepath")
            karafan_speed = gr.Dropdown(label="Quality", choices=SPEEDS, value="Medium")
            karafan_recipe = gr.Dropdown(label="Recipe", choices=RECIPES, value=-1)
            button = gr.Button("Separate", variant="primary")
        with gr.Column():
            karafan_vocals = gr.Audio(label="Vocals")
            karafan_music = gr.Audio(label="Music")
            karafan_info = gr.Textbox(label="Files", interactive=False)
    button.click(
        inputs=[karafan_input, karafan_speed, karafan_recipe],
        outputs=[karafan_vocals, karafan_music, karafan_info],
        fn=_separate,
        api_name="karafan",
    )


def extension__tts_generation_webui():
    ui()

    return {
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
    }


if __name__ == "__main__":
    if "demo" in locals():
        locals()["demo"].close()
    with gr.Blocks() as demo:
        with gr.Tab("KaraFan", id="karafan"):
            ui()

    demo.launch(
        server_port=7771,
    )
