import ast
import math
import os
import platform
import re
import subprocess
import sys
import threading
import unicodedata
import webbrowser
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable
from urllib.parse import quote_plus


@dataclass(frozen=True)
class CommandRoute:
    pattern: re.Pattern[str]
    action: Callable[[re.Match[str]], str]


_WAKE_PREFIXES = (
    "hello",
    "hi",
    "hey",
    "mara",
    "jarvis",
    "हॅलो",
    "मारा",
    "नमस्कार",
    "नमस्ते",
)
_MATH_PUNCTUATION = set("+-*/%()")
_volume_com_initialized = threading.local()
_search_files_handler: Callable[[str], str] | None = None
_voice_switch_handler: Callable[[str], str] | None = None
_vscode_candidates_handler: Callable[[], list[Path]] | None = None


def configure_legacy_handlers(
    *,
    search_files: Callable[[str], str] | None = None,
    switch_voice: Callable[[str], str] | None = None,
    vscode_candidates: Callable[[], list[Path]] | None = None,
) -> None:
    global _search_files_handler, _voice_switch_handler, _vscode_candidates_handler
    _search_files_handler = search_files
    _voice_switch_handler = switch_voice
    _vscode_candidates_handler = vscode_candidates


def normalize_command(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text).casefold()
    cleaned_characters = []
    for index, character in enumerate(normalized):
        if character in {"'", "’"}:
            continue
        if (
            character == "."
            and index > 0
            and index + 1 < len(normalized)
            and normalized[index - 1].isdigit()
            and normalized[index + 1].isdigit()
        ):
            cleaned_characters.append(character)
            continue
        if (
            unicodedata.category(character)[0] == "P"
            and character not in _MATH_PUNCTUATION
        ):
            cleaned_characters.append(" ")
        else:
            cleaned_characters.append(character)
    cleaned = "".join(cleaned_characters)
    normalized = " ".join(cleaned.split())
    while normalized:
        prefix = next(
            (
                wake
                for wake in _WAKE_PREFIXES
                if normalized.startswith(wake + " ")
            ),
            None,
        )
        if prefix is None:
            break
        remainder = normalized[len(prefix):].strip()
        if not remainder or remainder in _WAKE_PREFIXES:
            break
        normalized = remainder
    return normalized


def _current_time() -> str:
    return f"The local time is {datetime.now().astimezone().strftime('%I:%M %p')}."


def _current_date() -> str:
    return f"Today's date is {datetime.now().astimezone().strftime('%B %d, %Y')}."


def _open_url(url: str, confirmation: str) -> str:
    if webbrowser.open(url):
        return confirmation
    return "I couldn't open the browser."


def _vscode_candidates() -> list[Path]:
    candidates = []
    local_app_data = os.environ.get("LOCALAPPDATA")
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    if local_app_data:
        candidates.append(
            Path(local_app_data) / "Programs" / "Microsoft VS Code" / "Code.exe"
        )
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
        candidates = (
            _vscode_candidates_handler()
            if _vscode_candidates_handler is not None
            else _vscode_candidates()
        )
        for executable in candidates:
            if not executable.is_file():
                continue
            startfile = getattr(os, "startfile", None)
            if startfile is not None:
                startfile(str(executable))
            else:
                subprocess.Popen([str(executable)])
            return "Opening VS Code."
        return "I couldn't find VS Code. Install it or add it to PATH."


def _open_application(executable: str, name: str) -> str:
    subprocess.Popen([executable])
    return f"Opening {name}."


def _open_google_search(query: str) -> str:
    return _open_url(
        f"https://www.google.com/search?q={quote_plus(query)}",
        "Searching Google.",
    )


def _evaluate_expression(expression: str) -> int | float:
    if len(expression) > 128:
        raise ValueError("Expression is too long.")
    tree = ast.parse(expression, mode="eval")
    if len(list(ast.walk(tree))) > 32:
        raise ValueError("Expression is too complex.")

    operators = {
        ast.Add: lambda left, right: left + right,
        ast.Sub: lambda left, right: left - right,
        ast.Mult: lambda left, right: left * right,
        ast.Div: lambda left, right: left / right,
        ast.FloorDiv: lambda left, right: left // right,
        ast.Mod: lambda left, right: left % right,
        ast.Pow: lambda left, right: left**right,
    }

    def evaluate(node: ast.AST) -> int | float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if isinstance(node.value, int) and node.value.bit_length() > 333:
                raise ValueError("Number is too large.")
            if isinstance(node.value, float) and not math.isfinite(node.value):
                raise ValueError("Number is not finite.")
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent is too large.")
            if isinstance(node.op, ast.Pow) and abs(left) > 1_000_000 and abs(right) > 2:
                raise ValueError("Result is too large.")
            value = operators[type(node.op)](left, right)
            if type(value) not in (int, float):
                raise ValueError("Only real arithmetic is supported.")
            if isinstance(value, int) and value.bit_length() > 333:
                raise ValueError("Result is too large.")
            if isinstance(value, float) and (
                not math.isfinite(value) or abs(value) > 1e100
            ):
                raise ValueError("Result is too large.")
            return value
        raise ValueError("Only basic arithmetic is supported.")

    return evaluate(tree.body)


def _format_number(value: int | float) -> str:
    return format(value, ".10g") if isinstance(value, float) else str(value)


def _calculate(match: re.Match[str]) -> str:
    expression = match.group(1).strip()
    try:
        result = _evaluate_expression(expression)
    except (SyntaxError, TypeError, ValueError, ZeroDivisionError, OverflowError):
        return "I couldn't evaluate that arithmetic expression."
    return f"The result is {_format_number(result)}."


def _system_info() -> str:
    return (
        f"OS: {platform.system()}; release: {platform.release()}; "
        f"architecture: {platform.machine()}; Python: {platform.python_version()}."
    )


def _battery_status() -> str:
    try:
        import psutil
    except ImportError:
        return "Battery status is unavailable; install psutil to enable it."
    try:
        battery = psutil.sensors_battery()
    except (OSError, NotImplementedError):
        return "Battery status is unavailable on this device."
    if battery is None:
        return "Battery status is unavailable on this device."
    if battery.percent is None:
        return "Battery status is unavailable on this device."
    state = "charging" if battery.power_plugged else "not charging"
    return f"Battery is at {battery.percent:.0f}% and is {state}."


def _get_windows_volume_endpoint():
    try:
        import comtypes
        from comtypes import CLSCTX_ALL
        from ctypes import POINTER, cast
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    except ImportError as exc:
        raise RuntimeError(
            "Install pycaw and comtypes to control Windows volume."
        ) from exc

    comtypes.CoInitialize()
    _volume_com_initialized.value = True
    try:
        speakers = AudioUtilities.GetSpeakers()
        interface = speakers.Activate(
            IAudioEndpointVolume._iid_,
            CLSCTX_ALL,
            None,
        )
        return cast(interface, POINTER(IAudioEndpointVolume))
    except Exception:
        try:
            comtypes.CoUninitialize()
        finally:
            _volume_com_initialized.value = False
        raise


def _release_windows_volume_endpoint() -> None:
    if not getattr(_volume_com_initialized, "value", False):
        return
    try:
        from comtypes import CoUninitialize
    except ImportError:
        _volume_com_initialized.value = False
        return
    try:
        CoUninitialize()
    finally:
        _volume_com_initialized.value = False


def _volume_action(action: str) -> str:
    try:
        endpoint = _get_windows_volume_endpoint()
        if action == "unmute":
            endpoint.SetMute(False, None)
            return "Volume unmuted."
        if action == "mute":
            endpoint.SetMute(True, None)
            return "Volume muted."

        if action == "up" and endpoint.GetMute():
            endpoint.SetMute(False, None)
        current = endpoint.GetMasterVolumeLevelScalar()
        updated = min(1.0, current + 0.1) if action == "up" else max(0.0, current - 0.1)
        endpoint.SetMasterVolumeLevelScalar(updated, None)
        direction = "increased" if action == "up" else "decreased"
        return f"Volume {direction} to {round(updated * 100)}%."
    except (ImportError, OSError, RuntimeError) as exc:
        return f"Windows volume control is unavailable: {exc}"
    except Exception as exc:
        return f"Windows volume control failed: {exc}"
    finally:
        _release_windows_volume_endpoint()


def _run_shutdown(action: str) -> str:
    if action == "shutdown":
        subprocess.Popen(["shutdown.exe", "/s", "/t", "0"])
        return "Shutting down Windows."
    subprocess.Popen(["shutdown.exe", "/r", "/t", "0"])
    return "Restarting Windows."


def _search_files(keyword: str) -> str:
    if _search_files_handler is not None:
        return _search_files_handler(keyword)
    return "File search is unavailable."


def _switch_voice(voice: str) -> str:
    if _voice_switch_handler is not None:
        return _voice_switch_handler(voice)
    return "Voice switching is unavailable."


def _route(pattern: str, action: Callable[[re.Match[str]], str]) -> CommandRoute:
    return CommandRoute(re.compile(pattern), action)


_NAVIGATION_VIEW_ALIASES = {
    "dashboard": ("dashboard", "डॅशबोर्ड", "शबोर्ड", "होम", "home"),
    "chat": ("chat", "ai chat", "चॅट"),
    "voice": ("voice", "voice settings", "व्हॉईस"),
    "knowledge": ("knowledge", "rag", "दस्तऐवज", "नॉलेज"),
    "automation": ("automation", "ऑटोमेशन", "कमांड्स"),
    "models": ("models", "मॉडेल्स"),
    "settings": ("settings", "सेटिंग्ज", "सेटिंग"),
}
_NAVIGATION_ALIAS_TO_VIEW = {
    alias: view
    for view, aliases in _NAVIGATION_VIEW_ALIASES.items()
    for alias in aliases
}
_NAVIGATION_CONFIRMATIONS = {
    "dashboard": "डॅशबोर्ड उघडत आहे.",
    "chat": "चॅट उघडत आहे.",
    "voice": "व्हॉईस सेटिंग्ज उघडत आहे.",
    "knowledge": "नॉलेज उघडत आहे.",
    "automation": "ऑटोमेशन उघडत आहे.",
    "models": "मॉडेल्स उघडत आहे.",
    "settings": "सेटिंग्ज उघडत आहे.",
}


def _strip_navigation_actions(text: str) -> str:
    without_actions = re.sub(
        r"(?<!\S)(?:go to|switch to|navigate to|open|show|उघडा|उघड|दाखवा|खोलो)(?!\S)",
        " ",
        text,
    )
    without_articles = re.sub(r"(?<!\S)the(?!\S)", " ", without_actions)
    return " ".join(without_articles.split())


def match_navigation_view(text: str) -> str | None:
    normalized = _strip_navigation_actions(normalize_command(text))
    return _NAVIGATION_ALIAS_TO_VIEW.get(normalized)


def _navigate_view(match: re.Match[str]) -> str:
    view = _NAVIGATION_ALIAS_TO_VIEW[match.group(0)]
    return _NAVIGATION_CONFIRMATIONS[view]


_NAVIGATION_ROUTE = _route(
    r"^(?:"
    + "|".join(
        re.escape(alias)
        for alias in sorted(_NAVIGATION_ALIAS_TO_VIEW, key=len, reverse=True)
    )
    + r")$",
    _navigate_view,
)


COMMANDS: dict[str, tuple[CommandRoute, ...]] = {
    "navigate_view": (_NAVIGATION_ROUTE,),
    "exit": (
        _route(
            r"^(?:exit|quit|stop|stop mara|exit mara|बंद|बंद करा|बंद हो|मारा बंद कर|"
            r"बंद कर|मारा बंद करो|थांब|थांबा)$",
            lambda _match: "Goodbye.",
        ),
    ),
    "volume": (
        _route(
            r"^(?:unmute|volume unmute|आवाज चालू|आवाज़ चालू|अनम्यूट करो|"
            r"म्यूट हटाओ|वॉल्यूम चालू)$",
            lambda _match: _volume_action("unmute"),
        ),
        _route(
            r"^(?:mute|volume mute|आवाज म्यूट|आवाज़ म्यूट|आवाज बंद|आवाज़ बंद|"
            r"वॉल्यूम म्यूट करो)$",
            lambda _match: _volume_action("mute"),
        ),
        _route(
            r"^(?:volume up|increase volume|raise volume|louder|आवाज वाढव|"
            r"आवाज वाढवा|आवाज़ बढ़ाओ|वॉल्यूम बढ़ाओ|आवाज तेज करो)$",
            lambda _match: _volume_action("up"),
        ),
        _route(
            r"^(?:volume down|decrease volume|lower volume|quieter|आवाज कमी|"
            r"आवाज कमी करा|आवाज़ कम करो|वॉल्यूम कम करो|आवाज घटाओ)$",
            lambda _match: _volume_action("down"),
        ),
    ),
    "shutdown": (
        _route(
            r"^(?:confirm shutdown|confirm shut down|yes shutdown|shutdown confirm|"
            r"शटडाउन की पुष्टि|शटडाउन पुष्टी करा)$",
            lambda _match: _run_shutdown("shutdown"),
        ),
        _route(
            r"^(?:shutdown|shut down|power off|shutdown computer|"
            r"computer shutdown|संगणक बंद करा|कंप्यूटर बंद करो)$",
            lambda _match: (
                "Please confirm by saying 'confirm shutdown' before I shut down Windows."
            ),
        ),
    ),
    "restart": (
        _route(
            r"^(?:confirm restart|confirm reboot|yes restart|restart confirm|"
            r"रीस्टार्ट की पुष्टि|रीस्टार्ट पुष्टी करा)$",
            lambda _match: _run_shutdown("restart"),
        ),
        _route(
            r"^(?:restart|reboot|restart computer|restart windows|"
            r"रीस्टार्ट करो|कंप्यूटर रीस्टार्ट करो|संगणक पुन्हा सुरू करा)$",
            lambda _match: (
                "Please confirm by saying 'confirm restart' before I restart Windows."
            ),
        ),
    ),
    "time": (
        _route(
            r"^(?:time|what time|what time is it|current time|time now|"
            r"वेळ|वेळ काय झाली|आता किती वाजले|आत्ता किती वाजले|"
            r"समय बताओ|समय क्या हुआ|कितने बजे|अभी कितना समय हुआ)$",
            lambda _match: _current_time(),
        ),
    ),
    "date": (
        _route(
            r"^(?:date|today date|todays date|what is the date|"
            r"आजची तारीख|आज कोणता वार|आजचा वार|आज की तारीख|आज कौन सा दिन|"
            r"आज कौनसी तारीख)$",
            lambda _match: _current_date(),
        ),
    ),
    "greeting": (
        _route(
            r"^(?:hello|hi|hey|hey mara|hello mara|नमस्कार|हॅलो|हलो|नमस्ते)$",
            lambda _match: "Hello! I'm MARA AI. How can I help?",
        ),
    ),
    "youtube": (
        _route(
            r"^(?:(?:open\s+)?you\s*tube|ओपन यूट्यूब|"
            r"यूट्यूब(?:\s+(?:उघड|उघडा|खोलो|खोलें))?)$",
            lambda _match: _open_url("https://www.youtube.com", "Opening YouTube."),
        ),
    ),
    "google": (
        _route(
            r"^(?:google|open google|google open|गूगल उघड|गूगल खोलो)$",
            lambda _match: _open_url("https://www.google.com", "Opening Google."),
        ),
        _route(
            r"^(?:google search(?: for)?|search google for|open google for)\s+(.+)$",
            lambda match: _open_google_search(match.group(1)),
        ),
        _route(
            r"^google\s+(?!search\b|open\b)(.+)$",
            lambda match: _open_google_search(match.group(1)),
        ),
    ),
    "browser": (
        _route(
            r"^(?:open browser|open web browser|browser|browser open|"
            r"ब्राउझर उघड|ब्राउझर उघडा|ब्राउजर खोलो|ब्राउज़र खोलो)$",
            lambda _match: _open_url(
                "https://www.google.com",
                "Opening your browser.",
            ),
        ),
    ),
    "vscode": (
        _route(
            r"^(?:open\s+(?:vs\s*code|vscode|visual studio code)|"
            r"(?:vs\s*code|vscode|visual studio code)\s+(?:उघड|उघडा|उघडं)|"
            r"व्हीएस कोड उघड|व्हीएस कोड उघडा|वीएस कोड खोलो|वी एस कोड खोलो)$",
            lambda _match: _open_vscode(),
        ),
    ),
    "calculator": (
        _route(
            r"^(?:open calculator|calculator|calc|कॅल्क्युलेटर उघड|"
            r"कैलकुलेटर खोलो)$",
            lambda _match: _open_application("calc.exe", "Calculator"),
        ),
        _route(
            r"^(?:calculate|compute|हिशोब कर|हिशेब कर|हिसाब करो|गणना करो)\s+(.+)$",
            _calculate,
        ),
        _route(
            r"^([0-9\s()+\-*/%.]+)$",
            lambda match: _calculate(match)
            if re.search(r"[+\-*/%]", match.group(1))
            else "I couldn't evaluate that arithmetic expression.",
        ),
    ),
    "notepad": (
        _route(
            r"^(?:open notepad|notepad|नोटपैड खोलो|नोटपॅड उघड)$",
            lambda _match: _open_application("notepad.exe", "Notepad"),
        ),
    ),
    "file_explorer": (
        _route(
            r"^(?:open (?:file )?explorer|file explorer|explorer|"
            r"फाइल एक्सप्लोरर खोलो|फाईल एक्सप्लोरर उघड)$",
            lambda _match: _open_application("explorer.exe", "File Explorer"),
        ),
    ),
    "system_info": (
        _route(
            r"^(?:system info|system information|computer info|"
            r"सिस्टम जानकारी|सिस्टम माहिती|माझी सिस्टम माहिती)$",
            lambda _match: _system_info(),
        ),
    ),
    "battery": (
        _route(
            r"^(?:battery|battery status|बैटरी|बैटरी की स्थिति|"
            r"बॅटरी|बॅटरी स्थिती)$",
            lambda _match: _battery_status(),
        ),
    ),
    "lock": (
        _route(
            r"^(?:lock|lock computer|lock workstation|"
            r"कंप्यूटर लॉक करो|संगणक लॉक करा)$",
            lambda _match: _lock_workstation(),
        ),
    ),
    "weather": (
        _route(
            r"^(?:weather|weather today|what is the weather|"
            r"आज का मौसम|मौसम बताओ|आजचे हवामान|हवामान काय आहे)$",
            lambda _match: "Live weather is not connected yet.",
        ),
    ),
    "web_search": (
        _route(
            r"^(?:search (?:the )?web for|web search for|search for|"
            r"वेब पर खोजो|गूगल पर खोजो|गूगलवर शोध)\s+(.+)$",
            lambda match: _open_google_search(match.group(1)),
        ),
    ),
    "identity": (
        _route(
            r"^(?:who are you|what are you|identify yourself|identity|"
            r"तुम कौन हो|आप कौन हैं|तुम्हारा नाम क्या है|तुम्ही कोण आहात)$",
            lambda _match: (
                "I am MARA AI (Maroti AI Response Assistant), your local "
                "J.A.R.V.I.S.-style assistant."
            ),
        ),
    ),
    "mara_ui": (
        _route(
            r"^(?:open mara ui|open mara ai|open chat|"
            r"mara ui उघड|मारा एआय उघड|चॅट उघड)$",
            lambda _match: _open_url(
                "http://127.0.0.1:8000",
                "Opening the MARA AI chat.",
            ),
        ),
    ),
    "file_search": (
        _route(
            r"^(?:search\s+files?(?:\s+for)?|find\s+files?(?:\s+for)?|"
            r"फाइल\s+शोध|फाईल\s+शोध|फ़ाइल\s+खोज)\s+(.+)$",
            lambda match: _search_files(match.group(1)),
        ),
    ),
    "voice": (
        _route(
            r"^(?:use manohar|manohar voice|switch to manohar|"
            r"use male|male voice|switch to male|मनोहर आवाज|पुरुष आवाज)$",
            lambda _match: _switch_voice("manohar"),
        ),
        _route(
            r"^(?:use aarohi|aarohi voice|switch to aarohi|"
            r"use female|female voice|switch to female|आरोही आवाज|स्त्री आवाज)$",
            lambda _match: _switch_voice("aarohi"),
        ),
    ),
}


def _lock_workstation() -> str:
    subprocess.Popen(["rundll32.exe", "user32.dll,LockWorkStation"])
    return "Locking the workstation."


def is_exit_command(text: str) -> bool:
    normalized = normalize_command(text)
    return any(route.pattern.fullmatch(normalized) for route in COMMANDS["exit"])


def try_local_command(text: str) -> str | None:
    normalized = normalize_command(text)
    for category, routes in COMMANDS.items():
        if category == "calculator":
            continue
        route_text = (
            _strip_navigation_actions(normalized)
            if category == "navigate_view"
            else normalized
        )
        for route in routes:
            match = route.pattern.fullmatch(route_text)
            if match is None:
                continue
            try:
                return route.action(match)
            except FileNotFoundError:
                return "I couldn't find the requested application."
            except OSError as exc:
                return f"I couldn't complete that local action: {exc.strerror or exc}."

    for route in COMMANDS["calculator"]:
        match = route.pattern.fullmatch(normalized)
        if match is None:
            continue
        try:
            return route.action(match)
        except FileNotFoundError:
            return "I couldn't find the requested application."
        except OSError as exc:
            return f"I couldn't complete that local action: {exc.strerror or exc}."
    return None
