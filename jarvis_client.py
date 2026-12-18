import argparse
import asyncio
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Callable

import httpx
from dotenv import load_dotenv
import mara_commands
from mara_commands import is_exit_command, normalize_command, try_local_command

load_dotenv()

PROJECT_DIR = Path(__file__).resolve().parent
MARA_CHAT_URL = "http://127.0.0.1:8000/api/v1/chat"
IGNORED_DIRECTORIES = {".venv", ".git", "__pycache__"}
MARATHI_VOICE_PRESETS = {
    "aarohi": "mr-IN-AarohiNeural",
    "आरोही": "mr-IN-AarohiNeural",
    "female": "mr-IN-AarohiNeural",
    "manohar": "mr-IN-ManoharNeural",
    "मनोहर": "mr-IN-ManoharNeural",
    "male": "mr-IN-ManoharNeural",
}
_VOICE_LABELS = {
    "mr-IN-AarohiNeural": "आरोही",
    "mr-IN-ManoharNeural": "मनोहर",
}


def _resolve_marathi_voice(voice_input: str) -> str:
    normalized = unicodedata.normalize("NFC", voice_input.strip()).casefold()
    for alias, voice_id in MARATHI_VOICE_PRESETS.items():
        if normalized == alias.casefold():
            return voice_id
    for voice_id in _VOICE_LABELS:
        if normalized == voice_id.casefold():
            return voice_id
    raise ValueError(
        "Choose Aarohi or Manohar, or provide a supported mr-IN voice ID."
    )


try:
    ACTIVE_MARATHI_VOICE = _resolve_marathi_voice(
        os.environ.get("JARVIS_MARATHI_VOICE", "mr-IN-AarohiNeural")
    )
except ValueError:
    ACTIVE_MARATHI_VOICE = "mr-IN-AarohiNeural"


def set_marathi_voice(voice_input: str) -> str:
    global ACTIVE_MARATHI_VOICE
    ACTIVE_MARATHI_VOICE = _resolve_marathi_voice(voice_input)
    return f"आवाज बदलला आहे: {_VOICE_LABELS[ACTIVE_MARATHI_VOICE]}."


def _normalize(text: str) -> str:
    return normalize_command(text)


def _vscode_candidates() -> list[Path]:
    candidates = []
    local_app_data = os.environ.get("LOCALAPPDATA")
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    if local_app_data:
        candidates.append(Path(local_app_data) / "Programs" / "Microsoft VS Code" / "Code.exe")
    candidates.extend(
        [
            Path(program_files) / "Microsoft VS Code" / "Code.exe",
            Path(program_files_x86) / "Microsoft VS Code" / "Code.exe",
        ]
    )
    return candidates


def _open_vscode() -> str:
    try:
        subprocess.Popen(["code"])
        return "Opening VS Code."
    except FileNotFoundError:
        for executable in _vscode_candidates():
            if not executable.is_file():
                continue
            startfile = getattr(os, "startfile", None)
            if startfile is not None:
                startfile(str(executable))
            else:
                subprocess.Popen([str(executable)])
            return "Opening VS Code."
        return "I couldn't find VS Code. Install it or add it to PATH."


def _open_url(url: str, confirmation: str) -> str:
    if webbrowser.open(url):
        return confirmation
    return "I couldn't open the browser."


def _search_roots() -> list[Path]:
    roots = [PROJECT_DIR]
    configured = os.environ.get("JARVIS_SEARCH_DIRS", "")
    roots.extend(
        Path(entry.strip()).expanduser()
        for entry in configured.split(";")
        if entry.strip()
    )
    unique_roots = []
    seen = set()
    for root in roots:
        resolved = root.resolve()
        if resolved not in seen and resolved.is_dir():
            unique_roots.append(resolved)
            seen.add(resolved)
    return unique_roots


def _search_local_files(keyword: str) -> tuple[int, list[Path]]:
    needle = keyword.casefold()
    count = 0
    displayed: list[Path] = []
    seen: set[Path] = set()

    for root in _search_roots():
        for current_dir, directories, filenames in os.walk(root, followlinks=False):
            directories[:] = sorted(
                name for name in directories
                if name.casefold() not in IGNORED_DIRECTORIES
            )
            for filename in sorted(filenames):
                if needle not in filename.casefold():
                    continue
                path = (Path(current_dir) / filename).resolve()
                if path in seen:
                    continue
                seen.add(path)
                count += 1
                if len(displayed) < 5:
                    displayed.append(path)
    return count, displayed


def _search_files(keyword: str) -> str:
    if not keyword.strip():
        return "Please say the filename or keyword you want to search for."

    count, paths = _search_local_files(keyword.strip())
    print(f"File search results for {keyword.strip()!r}:")
    for path in paths:
        print(path)
    if count == 0:
        return f"No files found matching {keyword.strip()}."
    return f"Found {count} matching file{'s' if count != 1 else ''}."


mara_commands.configure_legacy_handlers(
    search_files=lambda keyword: _search_files(keyword),
    switch_voice=lambda voice: set_marathi_voice(voice),
    vscode_candidates=lambda: _vscode_candidates(),
)


def _current_time() -> str:
    return f"The local time is {datetime.now().astimezone().strftime('%I:%M %p')}."


def _current_date() -> str:
    return f"Today's date is {datetime.now().astimezone().strftime('%B %d, %Y')}."


def speak_text(text: str) -> None:
    if re.search(r"[\u0900-\u097f]", text):
        voice = ACTIVE_MARATHI_VOICE
    else:
        voice = "en-IN-NeerjaNeural"

    try:
        _speak_with_edge_tts(text, voice)
    except Exception as edge_error:
        try:
            _speak_with_pyttsx3(text)
        except Exception as fallback_error:
            raise RuntimeError(
                f"Neural and fallback speech playback failed: {fallback_error}"
            ) from edge_error


def _speak_with_edge_tts(text: str, voice: str) -> None:
    import edge_tts
    import pygame

    audio_path: str | None = None
    mixer_initialized = False
    music_loaded = False
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as audio_file:
            audio_path = audio_file.name

        async def generate_audio() -> None:
            await edge_tts.Communicate(text, voice).save(audio_path)

        asyncio.run(generate_audio())
        pygame.mixer.init()
        mixer_initialized = True
        pygame.mixer.music.load(audio_path)
        music_loaded = True
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.1)
    finally:
        try:
            if music_loaded:
                pygame.mixer.music.unload()
        finally:
            try:
                if mixer_initialized:
                    pygame.mixer.quit()
            finally:
                if audio_path is not None:
                    try:
                        os.unlink(audio_path)
                    except FileNotFoundError:
                        pass


def _speak_with_pyttsx3(text: str) -> None:
    import pyttsx3

    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()


def handle_transcript(
    text: str,
    conversation_id: str | None = None,
    speak: Callable[[str], None] = speak_text,
) -> tuple[str, str | None]:
    local_reply = try_local_command(text)
    if local_reply is not None:
        speak(local_reply)
        return local_reply, conversation_id

    load_dotenv()
    model = os.environ.get("MARA_GEMINI_MODEL", "gemini-3.8-flash").strip()
    try:
        response = httpx.post(
            MARA_CHAT_URL,
            json={
                "message": text,
                "conversation_id": conversation_id,
                "model": model or "gemini-3.8-flash",
            },
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        if (
            not isinstance(payload, dict)
            or not isinstance(payload.get("reply"), str)
            or not isinstance(payload.get("conversation_id"), str)
        ):
            raise ValueError("MARA AI returned an invalid chat response.")
        reply = payload["reply"]
        updated_conversation_id = payload["conversation_id"]
    except (httpx.HTTPError, ValueError) as exc:
        error = f"I couldn't reach MARA AI: {exc}"
        speak(error)
        return error, conversation_id

    speak(reply)
    return reply, updated_conversation_id


def _listen_for_transcript(
    speech_recognition: object,
    recognizer: object,
    language: str,
    mic_index: int = 1,
) -> str | None:
    try:
        with speech_recognition.Microphone(device_index=mic_index) as source:
            print("Listening...")
            audio = recognizer.listen(source, timeout=10, phrase_time_limit=6)
    except speech_recognition.WaitTimeoutError:
        print("No speech detected; retrying.")
        return None
    except (AttributeError, OSError) as exc:
        raise RuntimeError(
            "The microphone is unavailable. Check PyAudio and your microphone."
        ) from exc

    try:
        return recognizer.recognize_google(audio, language=language)
    except speech_recognition.UnknownValueError:
        print("Didn't catch that; please try again.")
    except speech_recognition.RequestError as exc:
        print(f"Speech recognition service unavailable: {exc}")
    return None


def _safe_speaker(no_tts: bool) -> Callable[[str], None]:
    if no_tts:
        return lambda _text: None

    def speak(text: str) -> None:
        try:
            speak_text(text)
        except Exception as exc:
            print(f"[TTS unavailable: {exc}]", file=sys.stderr)

    return speak


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="MARA / J.A.R.V.I.S. local assistant")
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Listen through a microphone instead of using typed input.",
    )
    parser.add_argument(
        "--lang",
        default="mr-IN",
        help="Speech recognition language (default: mr-IN, Marathi).",
    )
    parser.add_argument(
        "--mic-index",
        type=int,
        default=int(os.environ.get("JARVIS_MIC_INDEX", "1")),
        help="Microphone device index (default: JARVIS_MIC_INDEX or 1).",
    )
    parser.add_argument(
        "--voice-name",
        help="Marathi TTS voice: aarohi, manohar, or a supported mr-IN voice ID.",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable spoken replies.",
    )
    args = parser.parse_args(argv)
    if args.voice_name:
        try:
            confirmation = set_marathi_voice(args.voice_name)
        except ValueError as exc:
            parser.error(str(exc))
        print(confirmation)
    speaker = _safe_speaker(args.no_tts)
    conversation_id = None

    print(
        "MARA (J.A.R.V.I.S.) ready. Type a command or question "
        "(type 'exit' or 'थांब' to quit)."
    )

    speech_recognition = None
    recognizer = None
    if args.voice:
        try:
            import speech_recognition as speech_recognition_module
        except ImportError:
            print(
                'Voice mode requires optional dependencies. Install with: pip install ".[voice]"',
                file=sys.stderr,
            )
            return
        speech_recognition = speech_recognition_module
        recognizer = speech_recognition.Recognizer()
        recognizer.energy_threshold = 300
        print(
            f"Voice mode is listening in {args.lang} on microphone {args.mic_index}. "
            "Speech recognition sends audio to Google's service."
        )

    try:
        while True:
            if args.voice:
                try:
                    text = _listen_for_transcript(
                        speech_recognition,
                        recognizer,
                        args.lang,
                        args.mic_index,
                    )
                except RuntimeError as exc:
                    print(str(exc), file=sys.stderr)
                    return
                if text is None:
                    continue
                print(f"You: {text}")
            else:
                try:
                    text = input("You: ")
                except EOFError:
                    break

            if is_exit_command(text):
                goodbye = "Goodbye." if args.lang == "en-IN" else "पुन्हा भेटू."
                print(goodbye)
                speaker(goodbye)
                break

            reply, conversation_id = handle_transcript(
                text,
                conversation_id,
                speak=speaker,
            )
            print(f"MARA: {reply}")
    except KeyboardInterrupt:
        goodbye = "Goodbye." if args.lang == "en-IN" else "पुन्हा भेटू."
        print(f"\n{goodbye}")
        speaker(goodbye)


if __name__ == "__main__":
    main()
