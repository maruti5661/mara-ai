import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import jarvis_client
import mara_commands
import pytest


def test_english_vscode_command_uses_safe_argument_list(monkeypatch):
    popen = Mock()
    monkeypatch.setattr(jarvis_client.subprocess, "Popen", popen)

    reply = jarvis_client.try_local_command("OPEN VS CODE")

    assert reply == "Opening VS Code."
    assert popen.call_args.args == (["code"],)
    assert "shell" not in popen.call_args.kwargs


def test_vscode_command_falls_back_to_helpful_error(monkeypatch):
    popen = Mock(side_effect=FileNotFoundError("code not found"))
    monkeypatch.setattr(jarvis_client.subprocess, "Popen", popen)
    monkeypatch.setattr(jarvis_client, "_vscode_candidates", lambda: [])

    assert "couldn't find VS Code" in jarvis_client.try_local_command("open vscode")


def test_marathi_browser_command_opens_default_browser(monkeypatch):
    open_browser = Mock(return_value=True)
    monkeypatch.setattr(jarvis_client.webbrowser, "open", open_browser)

    reply = jarvis_client.try_local_command("ब्राउझर उघड")

    assert reply == "Opening your browser."
    open_browser.assert_called_once_with("https://www.google.com")


def test_marathi_vscode_command_is_recognized(monkeypatch):
    popen = Mock()
    monkeypatch.setattr(jarvis_client.subprocess, "Popen", popen)

    assert jarvis_client.try_local_command("VS Code उघड") == "Opening VS Code."
    popen.assert_called_once_with(["code"])


def test_mara_ui_command_opens_local_chat(monkeypatch):
    open_browser = Mock(return_value=True)
    monkeypatch.setattr(jarvis_client.webbrowser, "open", open_browser)

    assert jarvis_client.try_local_command("open mara ui") == "Opening the MARA AI chat."
    open_browser.assert_called_once_with("http://127.0.0.1:8000")


@pytest.mark.parametrize(
    "phrase",
    [
        "youtube",
        "you tube",
        "open youtube",
        "open you tube",
        "यूट्यूब उघड",
        "यूट्यूब",
    ],
)
def test_youtube_commands_open_youtube(monkeypatch, phrase):
    open_browser = Mock(return_value=True)
    monkeypatch.setattr(jarvis_client.webbrowser, "open", open_browser)

    assert jarvis_client.try_local_command(phrase) == "Opening YouTube."
    open_browser.assert_called_once_with("https://www.youtube.com")


def test_local_command_skips_api_and_speaks_confirmation(monkeypatch):
    monkeypatch.setattr(jarvis_client.webbrowser, "open", Mock(return_value=True))
    post = Mock()
    monkeypatch.setattr(jarvis_client.httpx, "post", post)
    spoken = []

    reply, conversation_id = jarvis_client.handle_transcript(
        "open browser",
        "existing-id",
        speak=spoken.append,
    )

    assert reply == "Opening your browser."
    assert conversation_id == "existing-id"
    assert spoken == [reply]
    post.assert_not_called()


def test_unrecognized_transcript_falls_back_with_existing_conversation(monkeypatch):
    monkeypatch.setenv("MARA_GEMINI_MODEL", "gemini-test-flash")
    response = Mock()
    response.json.return_value = {
        "reply": "MARA reply",
        "conversation_id": "updated-id",
    }
    monkeypatch.setattr(jarvis_client.httpx, "post", Mock(return_value=response))
    spoken = []

    reply, conversation_id = jarvis_client.handle_transcript(
        "Explain photosynthesis",
        "existing-id",
        speak=spoken.append,
    )

    assert reply == "MARA reply"
    assert conversation_id == "updated-id"
    assert spoken == ["MARA reply"]
    jarvis_client.httpx.post.assert_called_once_with(
        jarvis_client.MARA_CHAT_URL,
        json={
            "message": "Explain photosynthesis",
            "conversation_id": "existing-id",
            "model": "gemini-test-flash",
        },
        timeout=60,
    )


def test_typed_marathi_exit_speaks_goodbye_without_api_call(
    monkeypatch, capsys
):
    monkeypatch.setattr("builtins.input", Mock(return_value="बंद करा"))
    handler = Mock()
    speaker = Mock()
    monkeypatch.setattr(jarvis_client, "handle_transcript", handler)
    monkeypatch.setattr(jarvis_client, "_safe_speaker", lambda _no_tts: speaker)

    jarvis_client.main([])

    handler.assert_not_called()
    speaker.assert_called_once_with("पुन्हा भेटू.")
    assert "पुन्हा भेटू." in capsys.readouterr().out


def test_english_exit_uses_english_goodbye(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", Mock(return_value="quit"))
    handler = Mock()
    speaker = Mock()
    monkeypatch.setattr(jarvis_client, "handle_transcript", handler)
    monkeypatch.setattr(jarvis_client, "_safe_speaker", lambda _no_tts: speaker)

    jarvis_client.main(["--lang", "en-IN"])

    handler.assert_not_called()
    speaker.assert_called_once_with("Goodbye.")
    assert "Goodbye." in capsys.readouterr().out


def test_file_search_ignores_dependency_dirs_and_prints_at_most_five(
    monkeypatch, tmp_path, capsys
):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setattr(jarvis_client, "PROJECT_DIR", project)
    monkeypatch.setenv("JARVIS_SEARCH_DIRS", "")

    for index in range(7):
        (project / f"report_{index}.txt").write_text("match", encoding="utf-8")
    for directory in (".venv", ".git", "__pycache__"):
        ignored = project / directory
        ignored.mkdir()
        (ignored / "report_hidden.txt").write_text("ignored", encoding="utf-8")

    reply = jarvis_client.try_local_command("search file report")
    output = capsys.readouterr().out

    assert reply == "Found 7 matching files."
    displayed_paths = [
        line for line in output.splitlines()
        if line.endswith(".txt")
    ]
    assert len(displayed_paths) == 5
    assert all(directory not in line for line in displayed_paths for directory in (
        ".venv", ".git", "__pycache__"
    ))
    assert "report_hidden" not in output


def test_search_roots_include_configured_directories(monkeypatch, tmp_path):
    project = tmp_path / "project"
    documents = tmp_path / "documents"
    project.mkdir()
    documents.mkdir()
    monkeypatch.setattr(jarvis_client, "PROJECT_DIR", project)
    monkeypatch.setenv("JARVIS_SEARCH_DIRS", str(documents))

    assert jarvis_client._search_roots() == [project.resolve(), documents.resolve()]


def test_main_keeps_conversation_id_between_typed_turns(monkeypatch, capsys):
    input_text = Mock(side_effect=["first question", "follow-up", "exit"])
    handler = Mock(
        side_effect=[
            ("first answer", "conversation-1"),
            ("follow-up answer", "conversation-1"),
        ]
    )
    monkeypatch.setattr("builtins.input", input_text)
    monkeypatch.setattr(jarvis_client, "handle_transcript", handler)

    jarvis_client.main(["--no-tts"])

    assert handler.call_args_list[0].args == ("first question", None)
    assert handler.call_args_list[1].args == ("follow-up", "conversation-1")
    output = capsys.readouterr().out
    assert "MARA (J.A.R.V.I.S.) ready." in output
    assert "MARA: first answer" in output
    assert "MARA: follow-up answer" in output


@pytest.mark.parametrize(
    ("arguments", "expected_language"),
    [
        (["--voice", "--no-tts"], "mr-IN"),
        (["--voice", "--lang", "en-IN", "--no-tts"], "en-IN"),
    ],
)
def test_voice_mode_uses_configured_recognition_language(
    monkeypatch, arguments, expected_language
):
    recognizer = Mock()
    speech_module = SimpleNamespace(Recognizer=Mock(return_value=recognizer))
    monkeypatch.setitem(sys.modules, "speech_recognition", speech_module)
    listen = Mock(side_effect=["hello", "exit"])
    handler = Mock(return_value=("reply", "conversation-id"))
    monkeypatch.setattr(jarvis_client, "_listen_for_transcript", listen)
    monkeypatch.setattr(jarvis_client, "handle_transcript", handler)

    jarvis_client.main(arguments)

    assert listen.call_args_list[0].args[2] == expected_language
    assert recognizer.energy_threshold == 300
    handler.assert_called_once()
    assert handler.call_args.args == ("hello", None)


def test_voice_mode_passes_selected_microphone_and_recognition_timeouts(monkeypatch):
    source = object()
    microphone = Mock()
    microphone.return_value.__enter__ = Mock(return_value=source)
    microphone.return_value.__exit__ = Mock(return_value=False)
    recognizer = Mock()
    recognizer.listen.return_value = "audio"
    recognizer.recognize_google.return_value = "नमस्कार"
    speech_module = SimpleNamespace(
        Microphone=microphone,
        WaitTimeoutError=type("WaitTimeoutError", (Exception,), {}),
        UnknownValueError=type("UnknownValueError", (Exception,), {}),
        RequestError=type("RequestError", (Exception,), {}),
    )

    text = jarvis_client._listen_for_transcript(
        speech_module, recognizer, "mr-IN", mic_index=1
    )

    assert text == "नमस्कार"
    microphone.assert_called_once_with(device_index=1)
    recognizer.listen.assert_called_once_with(source, timeout=10, phrase_time_limit=6)
    recognizer.recognize_google.assert_called_once_with("audio", language="mr-IN")


@pytest.mark.parametrize(
    ("failure_name", "expected_message"),
    [
        ("WaitTimeoutError", "No speech detected; retrying."),
        ("UnknownValueError", "Didn't catch that; please try again."),
    ],
)
def test_voice_recognition_misses_are_retryable(
    failure_name, expected_message, capsys
):
    source = object()
    microphone = Mock()
    microphone.return_value.__enter__ = Mock(return_value=source)
    microphone.return_value.__exit__ = Mock(return_value=False)
    wait_timeout_error = type("WaitTimeoutError", (Exception,), {})
    unknown_value_error = type("UnknownValueError", (Exception,), {})
    request_error = type("RequestError", (Exception,), {})
    speech_module = SimpleNamespace(
        Microphone=microphone,
        WaitTimeoutError=wait_timeout_error,
        UnknownValueError=unknown_value_error,
        RequestError=request_error,
    )
    exception = getattr(speech_module, failure_name)
    recognizer = Mock()
    failure_target = recognizer.listen if failure_name == "WaitTimeoutError" else recognizer.recognize_google
    failure_target.side_effect = exception("retry")

    assert jarvis_client._listen_for_transcript(
        speech_module, recognizer, "mr-IN", mic_index=1
    ) is None
    assert expected_message in capsys.readouterr().out


@pytest.mark.parametrize(
    ("text", "environment", "expected_voice"),
    [
        ("नमस्कार", "mr-IN-ManoharNeural", "mr-IN-ManoharNeural"),
        ("Hello there", None, "en-IN-NeerjaNeural"),
    ],
)
def test_speak_text_selects_language_voice(
    monkeypatch, text, environment, expected_voice
):
    speak = Mock()
    monkeypatch.setattr(jarvis_client, "_speak_with_edge_tts", speak)
    if environment:
        monkeypatch.setattr(jarvis_client, "ACTIVE_MARATHI_VOICE", environment)
    else:
        monkeypatch.setattr(
            jarvis_client, "ACTIVE_MARATHI_VOICE", "mr-IN-AarohiNeural"
        )

    jarvis_client.speak_text(text)

    speak.assert_called_once_with(text, expected_voice)


@pytest.mark.parametrize(
    ("phrase", "expected_voice", "confirmation"),
    [
        ("use manohar", "mr-IN-ManoharNeural", "आवाज बदलला आहे: मनोहर."),
        ("manohar voice", "mr-IN-ManoharNeural", "आवाज बदलला आहे: मनोहर."),
        ("switch to manohar", "mr-IN-ManoharNeural", "आवाज बदलला आहे: मनोहर."),
        ("मनोहर आवाज", "mr-IN-ManoharNeural", "आवाज बदलला आहे: मनोहर."),
        ("पुरुष आवाज", "mr-IN-ManoharNeural", "आवाज बदलला आहे: मनोहर."),
        ("use aarohi", "mr-IN-AarohiNeural", "आवाज बदलला आहे: आरोही."),
        ("aarohi voice", "mr-IN-AarohiNeural", "आवाज बदलला आहे: आरोही."),
        ("switch to aarohi", "mr-IN-AarohiNeural", "आवाज बदलला आहे: आरोही."),
        ("आरोही आवाज", "mr-IN-AarohiNeural", "आवाज बदलला आहे: आरोही."),
        ("स्त्री आवाज", "mr-IN-AarohiNeural", "आवाज बदलला आहे: आरोही."),
    ],
)
def test_voice_switch_commands_update_active_voice(
    monkeypatch, phrase, expected_voice, confirmation
):
    monkeypatch.setattr(
        jarvis_client, "ACTIVE_MARATHI_VOICE", "mr-IN-AarohiNeural"
    )

    assert jarvis_client.try_local_command(phrase) == confirmation
    assert jarvis_client.ACTIVE_MARATHI_VOICE == expected_voice


@pytest.mark.parametrize(
    ("voice_name", "expected_voice", "confirmation"),
    [
        ("manohar", "mr-IN-ManoharNeural", "आवाज बदलला आहे: मनोहर."),
        ("male", "mr-IN-ManoharNeural", "आवाज बदलला आहे: मनोहर."),
        ("मनोहर", "mr-IN-ManoharNeural", "आवाज बदलला आहे: मनोहर."),
        ("आरोही", "mr-IN-AarohiNeural", "आवाज बदलला आहे: आरोही."),
        ("female", "mr-IN-AarohiNeural", "आवाज बदलला आहे: आरोही."),
        (
            "mr-IN-ManoharNeural",
            "mr-IN-ManoharNeural",
            "आवाज बदलला आहे: मनोहर.",
        ),
    ],
)
def test_set_marathi_voice_accepts_aliases_and_full_voice_ids(
    monkeypatch, voice_name, expected_voice, confirmation
):
    monkeypatch.setattr(
        jarvis_client, "ACTIVE_MARATHI_VOICE", "mr-IN-AarohiNeural"
    )

    assert jarvis_client.set_marathi_voice(voice_name) == confirmation
    assert jarvis_client.ACTIVE_MARATHI_VOICE == expected_voice


def test_set_marathi_voice_rejects_unsupported_voice():
    with pytest.raises(ValueError, match="Choose Aarohi or Manohar"):
        jarvis_client.set_marathi_voice("not-a-voice")


def test_voice_name_cli_sets_voice_and_prints_confirmation(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", Mock(return_value="exit"))
    monkeypatch.setattr(jarvis_client, "_safe_speaker", lambda _no_tts: Mock())
    monkeypatch.setattr(
        jarvis_client, "ACTIVE_MARATHI_VOICE", "mr-IN-AarohiNeural"
    )

    jarvis_client.main(["--voice-name", "manohar", "--no-tts"])

    assert jarvis_client.ACTIVE_MARATHI_VOICE == "mr-IN-ManoharNeural"
    assert "आवाज बदलला आहे: मनोहर." in capsys.readouterr().out


def test_voice_name_cli_rejects_unsupported_voice(monkeypatch):
    monkeypatch.setattr(
        jarvis_client, "ACTIVE_MARATHI_VOICE", "mr-IN-AarohiNeural"
    )

    with pytest.raises(SystemExit) as exc_info:
        jarvis_client.main(["--voice-name", "unsupported"])

    assert exc_info.value.code == 2
    assert jarvis_client.ACTIVE_MARATHI_VOICE == "mr-IN-AarohiNeural"


def test_speak_text_falls_back_to_pyttsx3_when_edge_tts_fails(monkeypatch):
    monkeypatch.setattr(jarvis_client, "load_dotenv", Mock())
    monkeypatch.setattr(
        jarvis_client,
        "_speak_with_edge_tts",
        Mock(side_effect=RuntimeError("offline")),
    )
    fallback = Mock()
    monkeypatch.setattr(jarvis_client, "_speak_with_pyttsx3", fallback)

    jarvis_client.speak_text("Hello")

    fallback.assert_called_once_with("Hello")


def test_edge_tts_playback_unloads_audio_and_deletes_temp_file(
    monkeypatch, tmp_path
):
    audio_path = {}

    async def save(path):
        audio_path["path"] = Path(path)
        audio_path["path"].write_bytes(b"fake mp3")

    communicator = Mock(return_value=SimpleNamespace(save=save))
    edge_module = SimpleNamespace(Communicate=communicator)
    music = SimpleNamespace(
        load=Mock(),
        play=Mock(),
        get_busy=Mock(return_value=False),
        unload=Mock(),
    )
    mixer = SimpleNamespace(init=Mock(), music=music, quit=Mock())
    pygame_module = SimpleNamespace(mixer=mixer)
    monkeypatch.setitem(sys.modules, "edge_tts", edge_module)
    monkeypatch.setitem(sys.modules, "pygame", pygame_module)
    monkeypatch.setattr(jarvis_client.tempfile, "tempdir", str(tmp_path))

    jarvis_client._speak_with_edge_tts("नमस्कार", "mr-IN-AarohiNeural")

    communicator.assert_called_once_with("नमस्कार", "mr-IN-AarohiNeural")
    music.load.assert_called_once()
    music.play.assert_called_once_with()
    music.unload.assert_called_once_with()
    mixer.quit.assert_called_once_with()
    assert not audio_path["path"].exists()


@pytest.mark.parametrize(
    ("text", "expected_prefix"),
    [
        ("वेळ काय झाली", "The local time is "),
        ("आता किती वाजले", "The local time is "),
        ("समय बताओ", "The local time is "),
        ("आजची तारीख", "Today's date is "),
        ("आज कोणता वार", "Today's date is "),
        ("आज की तारीख", "Today's date is "),
        ("hello", "Hello!"),
        ("नमस्ते", "Hello!"),
    ],
)
def test_multilingual_time_date_and_greeting_commands(text, expected_prefix):
    reply = jarvis_client.try_local_command(text)
    assert reply is not None
    assert reply.startswith(expected_prefix)


def test_command_normalization_strips_wake_words_and_punctuation():
    assert mara_commands.normalize_command("हॅलो, ओपन यूट्यूब!") == "ओपन यूट्यूब"
    assert mara_commands.normalize_command("today's date") == "todays date"
    assert mara_commands.normalize_command("hello mara") == "hello mara"
    assert mara_commands.normalize_command("हॅलो.") == "हॅलो"


def test_commands_match_after_speech_trailing_punctuation(monkeypatch):
    open_browser = Mock(return_value=True)
    monkeypatch.setattr(jarvis_client.webbrowser, "open", open_browser)

    assert jarvis_client.try_local_command("हॅलो.") is not None
    assert jarvis_client.try_local_command("हॅलो ओपन यूट्यूब.") is not None
    open_browser.assert_called_once_with("https://www.youtube.com")


@pytest.mark.parametrize(
    "phrase",
    ["हॅलो ओपन यूट्यूब", "यूट्यूब खोलो", "open youtube"],
)
def test_mixed_and_hindi_youtube_commands_use_safe_webbrowser(
    monkeypatch, phrase
):
    open_browser = Mock(return_value=True)
    monkeypatch.setattr(jarvis_client.webbrowser, "open", open_browser)

    assert jarvis_client.try_local_command(phrase) == "Opening YouTube."
    open_browser.assert_called_once_with("https://www.youtube.com")


def test_wake_word_marathi_vscode_command_uses_safe_argument_list(monkeypatch):
    popen = Mock()
    monkeypatch.setattr(jarvis_client.subprocess, "Popen", popen)

    assert jarvis_client.try_local_command("मारा व्हीएस कोड उघड") == "Opening VS Code."
    popen.assert_called_once_with(["code"])


def test_google_search_encodes_query_safely(monkeypatch):
    open_browser = Mock(return_value=True)
    monkeypatch.setattr(jarvis_client.webbrowser, "open", open_browser)

    assert jarvis_client.try_local_command("google search for birds / bees") == "Searching Google."
    open_browser.assert_called_once_with(
        "https://www.google.com/search?q=birds+%2F+bees"
    )


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("open calculator", ["calc.exe"]),
        ("open notepad", ["notepad.exe"]),
        ("open file explorer", ["explorer.exe"]),
    ],
)
def test_windows_application_commands_use_argument_lists(
    monkeypatch, phrase, expected
):
    popen = Mock()
    monkeypatch.setattr(jarvis_client.subprocess, "Popen", popen)

    assert jarvis_client.try_local_command(phrase).startswith("Opening ")
    popen.assert_called_once_with(expected)


def test_calculator_safely_evaluates_explicit_arithmetic():
    assert jarvis_client.try_local_command("हिशोब कर 25 + 15") == "The result is 40."
    assert jarvis_client.try_local_command("calculate (8 * 4) / 2") == "The result is 16."
    assert jarvis_client.try_local_command("calculate __import__('os')") == (
        "I couldn't evaluate that arithmetic expression."
    )


def test_calculator_opens_without_expression(monkeypatch):
    popen = Mock()
    monkeypatch.setattr(jarvis_client.subprocess, "Popen", popen)

    assert jarvis_client.try_local_command("calculator") == "Opening Calculator."
    popen.assert_called_once_with(["calc.exe"])


def test_volume_up_uses_endpoint_and_unmutes(monkeypatch):
    endpoint = Mock()
    endpoint.GetMute.return_value = True
    endpoint.GetMasterVolumeLevelScalar.return_value = 0.3
    get_endpoint = Mock(return_value=endpoint)
    monkeypatch.setattr(mara_commands, "_get_windows_volume_endpoint", get_endpoint)

    reply = jarvis_client.try_local_command("आवाज वाढव")

    assert reply == "Volume increased to 40%."
    get_endpoint.assert_called_once_with()
    endpoint.SetMute.assert_called_once_with(False, None)
    endpoint.SetMasterVolumeLevelScalar.assert_called_once_with(0.4, None)


def test_volume_unmute_route_is_checked_before_mute(monkeypatch):
    endpoint = Mock()
    monkeypatch.setattr(
        mara_commands, "_get_windows_volume_endpoint", Mock(return_value=endpoint)
    )

    assert jarvis_client.try_local_command("unmute") == "Volume unmuted."
    endpoint.SetMute.assert_called_once_with(False, None)
    endpoint.GetMasterVolumeLevelScalar.assert_not_called()


@pytest.mark.parametrize(
    ("initial", "phrase", "expected"),
    [(0.95, "volume up", 1.0), (0.05, "volume down", 0.0)],
)
def test_volume_steps_clamp_to_zero_and_one(monkeypatch, initial, phrase, expected):
    endpoint = Mock()
    endpoint.GetMute.return_value = False
    endpoint.GetMasterVolumeLevelScalar.return_value = initial
    monkeypatch.setattr(
        mara_commands, "_get_windows_volume_endpoint", Mock(return_value=endpoint)
    )

    jarvis_client.try_local_command(phrase)

    endpoint.SetMasterVolumeLevelScalar.assert_called_once_with(expected, None)


def test_shutdown_and_restart_require_explicit_confirmation(monkeypatch):
    popen = Mock()
    monkeypatch.setattr(jarvis_client.subprocess, "Popen", popen)

    assert "confirm" in jarvis_client.try_local_command("shutdown").lower()
    assert "confirm" in jarvis_client.try_local_command("restart").lower()
    popen.assert_not_called()

    assert jarvis_client.try_local_command("confirm shutdown") == "Shutting down Windows."
    assert jarvis_client.try_local_command("confirm restart") == "Restarting Windows."
    assert [call.args[0] for call in popen.call_args_list] == [
        ["shutdown.exe", "/s", "/t", "0"],
        ["shutdown.exe", "/r", "/t", "0"],
    ]


def test_lock_command_uses_allowlisted_windows_arguments(monkeypatch):
    popen = Mock()
    monkeypatch.setattr(jarvis_client.subprocess, "Popen", popen)

    assert jarvis_client.try_local_command("lock workstation") == "Locking the workstation."
    popen.assert_called_once_with(
        ["rundll32.exe", "user32.dll,LockWorkStation"]
    )


def test_system_info_weather_battery_and_identity_commands(monkeypatch):
    psutil = SimpleNamespace(
        sensors_battery=Mock(return_value=SimpleNamespace(percent=82, power_plugged=True))
    )
    monkeypatch.setitem(sys.modules, "psutil", psutil)

    system_info = jarvis_client.try_local_command("system info")
    battery = jarvis_client.try_local_command("battery")

    assert "OS:" in system_info
    assert "architecture:" in system_info
    assert "Python:" in system_info
    assert battery == "Battery is at 82% and is charging."
    assert jarvis_client.try_local_command("weather") == (
        "Live weather is not connected yet."
    )
    assert "MARA AI" in jarvis_client.try_local_command("who are you")


def test_browser_google_and_mara_ui_commands(monkeypatch):
    open_browser = Mock(return_value=True)
    monkeypatch.setattr(jarvis_client.webbrowser, "open", open_browser)

    assert jarvis_client.try_local_command("browser") == "Opening your browser."
    assert jarvis_client.try_local_command("google") == "Opening Google."
    assert jarvis_client.try_local_command("open mara ui") == "Opening the MARA AI chat."
    assert [call.args[0] for call in open_browser.call_args_list] == [
        "https://www.google.com",
        "https://www.google.com",
        "http://127.0.0.1:8000",
    ]


@pytest.mark.parametrize(
    "phrase",
    ["stop mara", "बंद", "बंद हो", "मारा बंद कर", "बंद करा"],
)
def test_exit_commands_return_safe_goodbye(phrase):
    assert mara_commands.is_exit_command(phrase)
    assert jarvis_client.try_local_command(phrase) == "Goodbye."


def test_unknown_local_command_returns_none():
    assert jarvis_client.try_local_command("tell me a story about the moon") is None


@pytest.mark.parametrize(
    "phrase",
    ["डॅशबोर्ड उघडा", "शबोर्ड उघडा", "open dashboard"],
)
def test_dashboard_navigation_command(phrase):
    assert jarvis_client.try_local_command(phrase) == "डॅशबोर्ड उघडत आहे."
    assert mara_commands.match_navigation_view(phrase) == "dashboard"

