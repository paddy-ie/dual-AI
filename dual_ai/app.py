from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
import traceback
import uuid
import webbrowser
from dataclasses import dataclass
from dataclasses import replace
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - optional dependency at runtime
    OpenAI = None

try:
    from mistralai import Mistral
except Exception:  # pragma: no cover - optional dependency at runtime
    Mistral = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = PROJECT_ROOT / "runs"
MEMORY_PATH = RUNS_DIR / "memory.json"
MAX_SESSION_TURNS = 8
MAX_PERSISTENT_TURNS = 20
MAX_CONTEXT_CHARS = 5000


@dataclass
class Config:
    openai_api_key: Optional[str]
    mistral_api_key: Optional[str]
    openai_model: str
    mistral_model: str
    judge: str
    speak: bool
    tts_voice: str
    tts_model: str
    mic: bool
    mic_seconds: int
    save: bool
    show_work: bool
    debate_rounds: int
    recommendation_mode: bool
    auto_escalate: bool
    max_auto_rounds: int


SYSTEM_BASE = (
    "You are an expert assistant in a two-model debate. Prioritize truth-seeking over harmony. "
    "Do not agree for politeness. Keep your own view unless the other assistant provides stronger evidence. "
    "State uncertainty when needed and give practical, step-by-step guidance where helpful. "
    "Be concise but complete."
)

CRITIQUE_PROMPT = (
    "Critique the other assistant's answer as a rigorous reviewer.\n"
    "Rules:\n"
    "- Identify at least 3 concrete weaknesses or disagreements when possible.\n"
    "- For each point, include: claim being challenged, why it is weak, and a better alternative.\n"
    "- Include at least 1 edge case or failure mode the other answer missed.\n"
    "- If you mostly agree, still find the highest-impact risk or assumption and challenge it.\n"
    "- Avoid vague praise.\n"
    "Focus on factual accuracy, missing context, weak assumptions, and practical tradeoffs."
)

REVISION_PROMPT = (
    "Revise your answer using the critique from the other assistant without blindly converging.\n"
    "Output exactly these sections:\n"
    "1) Kept from my prior answer\n"
    "2) Changed due to valid critique\n"
    "3) Rejected critique points (with reasons)\n"
    "4) Revised answer\n"
    "Rules:\n"
    "- Accept critique points only when they improve correctness.\n"
    "- Explicitly defend your position where disagreement remains.\n"
    "- Keep the final revised answer practical and decision-useful."
)

JUDGE_PROMPT = (
    "Synthesize the best final answer for the user from two debating assistants. "
    "Do not reward shallow agreement. Prefer the side with stronger evidence and reasoning.\n\n"
    "Output format:\n"
    "1) Recommendation: one clear suggestion.\n"
    "2) Why: key reasons and tradeoffs.\n"
    "3) Remaining disagreements: brief unresolved points and why your choice is still best.\n"
    "4) Risks and assumptions.\n"
    "5) Next actions: short actionable steps."
)


def load_config(args: argparse.Namespace) -> Config:
    load_dotenv()

    openai_api_key = os.getenv("OPENAI_API_KEY")
    mistral_api_key = os.getenv("MISTRAL_API_KEY")

    return Config(
        openai_api_key=openai_api_key,
        mistral_api_key=mistral_api_key,
        openai_model=args.openai_model,
        mistral_model=args.mistral_model,
        judge=args.judge,
        speak=args.speak,
        tts_voice=args.voice,
        tts_model=args.tts_model,
        mic=args.mic,
        mic_seconds=args.mic_seconds,
        save=not args.no_save,
        show_work=args.show_work,
        debate_rounds=max(1, args.debate_rounds),
        recommendation_mode=not args.disable_recommendation_mode,
        auto_escalate=not args.no_auto_escalate,
        max_auto_rounds=max(0, args.max_auto_rounds),
    )


def ensure_clients(cfg: Config):
    if cfg.openai_api_key and OpenAI is None:
        raise RuntimeError("openai package is not installed. Run: pip install openai")
    if cfg.mistral_api_key and Mistral is None:
        raise RuntimeError("mistralai package is not installed. Run: pip install mistralai")

    openai_client = OpenAI(api_key=cfg.openai_api_key) if cfg.openai_api_key else None
    mistral_client = Mistral(api_key=cfg.mistral_api_key) if cfg.mistral_api_key else None
    return openai_client, mistral_client


def record_microphone(seconds: int, sample_rate: int = 16000) -> Path:
    try:
        import sounddevice as sd
        import soundfile as sf
    except Exception as exc:  # pragma: no cover - optional dependency at runtime
        raise RuntimeError(
            "Voice input requires sounddevice and soundfile. "
            "Run: pip install sounddevice soundfile"
        ) from exc

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    audio_path = RUNS_DIR / f"mic_{int(time.time())}.wav"

    print(f"Recording {seconds}s of audio...", flush=True)
    recording = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1)
    sd.wait()
    sf.write(str(audio_path), recording, sample_rate)
    return audio_path


def transcribe_openai(openai_client: Any, audio_path: Path) -> str:
    with audio_path.open("rb") as audio_file:
        transcript = openai_client.audio.transcriptions.create(
            model="gpt-4o-mini-transcribe",
            file=audio_file,
        )
    return transcript.text


def openai_response(openai_client: Any, model: str, prompt: str, system: str) -> str:
    response = openai_client.responses.create(
        model=model,
        input=prompt,
        instructions=system,
    )
    if hasattr(response, "output_text") and response.output_text:
        return response.output_text
    # Fallback for older SDK response shapes
    try:
        return response.output[0].content[0].text
    except Exception:
        return str(response)


def mistral_response(mistral_client: Any, model: str, prompt: str, system: str) -> str:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]
    response = mistral_client.chat.complete(model=model, messages=messages)
    return response.choices[0].message.content


def synthesize(
    cfg: Config,
    openai_client: Any,
    mistral_client: Any,
    question: str,
    openai_answer: str,
    mistral_answer: str,
) -> str:
    judge_input = (
        f"User question:\n{question}\n\n"
        f"OpenAI answer:\n{openai_answer}\n\n"
        f"Mistral answer:\n{mistral_answer}\n\n"
        f"Instruction:\n{JUDGE_PROMPT}"
    )

    if cfg.judge == "openai":
        if not openai_client:
            raise RuntimeError("OpenAI judge selected but OPENAI_API_KEY is missing.")
        return openai_response(openai_client, cfg.openai_model, judge_input, SYSTEM_BASE)

    if cfg.judge == "mistral":
        if not mistral_client:
            raise RuntimeError("Mistral judge selected but MISTRAL_API_KEY is missing.")
        return mistral_response(mistral_client, cfg.mistral_model, judge_input, SYSTEM_BASE)

    combined = (
        "OpenAI answer:\n"
        f"{openai_answer}\n\n"
        "Mistral answer:\n"
        f"{mistral_answer}"
    )
    return combined


def speak_openai(openai_client: Any, text: str, model: str, voice: str) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    audio_path = RUNS_DIR / f"tts_{int(time.time())}.wav"

    with openai_client.audio.speech.with_streaming_response.create(
        model=model,
        voice=voice,
        input=text,
        format="wav",
    ) as response:
        response.stream_to_file(str(audio_path))

    return audio_path


def open_audio(path: Path) -> None:
    if sys.platform.startswith("win"):
        os.startfile(path)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        os.system(f"open \"{path}\"")
    else:
        os.system(f"xdg-open \"{path}\"")


def _word_set(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) >= 4}


def _contains_any(text: str, terms: List[str]) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in terms)


def _critique_quality_score(text: str) -> tuple[int, List[str]]:
    lowered = text.lower()
    score = 0
    signals: List[str] = []

    bullet_count = len(re.findall(r"(?m)^\s*(?:[-*]|\d+[.)])\s+", text))
    if bullet_count >= 3:
        score += 1
        signals.append("structured points")

    if "because" in lowered or "why it is weak" in lowered:
        score += 1
        signals.append("includes reasoning")

    if (
        "alternative" in lowered
        or "instead" in lowered
        or "better approach" in lowered
        or "i suggest" in lowered
    ):
        score += 1
        signals.append("offers alternative")

    if (
        "edge case" in lowered
        or "failure mode" in lowered
        or "risk" in lowered
        or "assumption" in lowered
    ):
        score += 1
        signals.append("covers risk/edge case")

    if len(text.split()) >= 110:
        score += 1
        signals.append("sufficient depth")

    return score, signals


def should_escalate_debate(
    openai_answer: str,
    mistral_answer: str,
    openai_critique: str,
    mistral_critique: str,
) -> tuple[bool, str]:
    if "unavailable (missing api key)" in openai_answer.lower():
        return False, "OpenAI unavailable"
    if "unavailable (missing api key)" in mistral_answer.lower():
        return False, "Mistral unavailable"

    openai_crit_score, _ = _critique_quality_score(openai_critique)
    mistral_crit_score, _ = _critique_quality_score(mistral_critique)
    min_quality = min(openai_crit_score, mistral_crit_score)
    if min_quality < 3:
        return (
            True,
            f"Critique quality too low (openai={openai_crit_score}/5, mistral={mistral_crit_score}/5)",
        )

    openai_words = _word_set(openai_answer)
    mistral_words = _word_set(mistral_answer)
    min_len = min(len(openai_words), len(mistral_words))
    overlap = len(openai_words & mistral_words) / max(1, min_len)

    positive_cues = ["recommend", "yes", "go ahead", "do it", "worth it"]
    negative_cues = ["avoid", "no", "do not", "don't", "not worth", "against"]

    openai_positive = _contains_any(openai_answer, positive_cues)
    openai_negative = _contains_any(openai_answer, negative_cues)
    mistral_positive = _contains_any(mistral_answer, positive_cues)
    mistral_negative = _contains_any(mistral_answer, negative_cues)

    opposite_recommendation = (openai_positive and mistral_negative) or (openai_negative and mistral_positive)
    if opposite_recommendation:
        return True, "Opposite recommendation detected"

    if overlap < 0.22:
        return True, f"Low semantic overlap ({overlap:.2f})"

    return False, f"Sufficient agreement ({overlap:.2f})"


def run_debate(cfg: Config, question: str, budget_fast: bool = False) -> Dict[str, Any]:
    openai_client, mistral_client = ensure_clients(cfg)

    if not openai_client and not mistral_client:
        raise RuntimeError("No API keys found. Set OPENAI_API_KEY and/or MISTRAL_API_KEY.")

    base_question = question
    if cfg.recommendation_mode:
        base_question = (
            f"{question}\n\n"
            "When useful, frame your answer as a decision recommendation with tradeoffs, assumptions, and concrete next steps."
        )

    openai_initial = "OpenAI unavailable (missing API key)."
    mistral_initial = "Mistral unavailable (missing API key)."

    # Run initial responses in parallel to reduce wall-clock latency.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures: Dict[str, concurrent.futures.Future[str]] = {}
        if openai_client:
            futures["openai"] = pool.submit(
                openai_response, openai_client, cfg.openai_model, base_question, SYSTEM_BASE
            )
        if mistral_client:
            futures["mistral"] = pool.submit(
                mistral_response, mistral_client, cfg.mistral_model, base_question, SYSTEM_BASE
            )

        if "openai" in futures:
            openai_initial = futures["openai"].result()
        if "mistral" in futures:
            mistral_initial = futures["mistral"].result()

    if cfg.show_work:
        print("\n--- OpenAI initial ---\n", openai_initial)
        print("\n--- Mistral initial ---\n", mistral_initial)

    openai_current = openai_initial
    mistral_current = mistral_initial
    openai_critique = "OpenAI critique skipped in budget-fast mode."
    mistral_critique = "Mistral critique skipped in budget-fast mode."
    openai_critique_score = 0
    mistral_critique_score = 0
    rounds: List[Dict[str, Any]] = []
    escalation_reason = "Skipped in budget-fast mode"
    base_rounds = cfg.debate_rounds
    target_rounds = base_rounds
    completed_rounds = 0

    while not budget_fast and completed_rounds < target_rounds:
        round_idx = completed_rounds
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            critique_futures: Dict[str, concurrent.futures.Future[str]] = {}
            if openai_client:
                critique_futures["openai"] = pool.submit(
                    openai_response,
                    openai_client,
                    cfg.openai_model,
                    f"{base_question}\n\nOther answer:\n{mistral_current}\n\n{CRITIQUE_PROMPT}",
                    SYSTEM_BASE,
                )
            if mistral_client:
                critique_futures["mistral"] = pool.submit(
                    mistral_response,
                    mistral_client,
                    cfg.mistral_model,
                    f"{base_question}\n\nOther answer:\n{openai_current}\n\n{CRITIQUE_PROMPT}",
                    SYSTEM_BASE,
                )
            openai_critique = (
                critique_futures["openai"].result()
                if "openai" in critique_futures
                else "OpenAI critique unavailable."
            )
            mistral_critique = (
                critique_futures["mistral"].result()
                if "mistral" in critique_futures
                else "Mistral critique unavailable."
            )

        if cfg.show_work:
            print(f"\n--- Round {round_idx + 1} OpenAI critique ---\n", openai_critique)
            print(f"\n--- Round {round_idx + 1} Mistral critique ---\n", mistral_critique)

        openai_critique_score, openai_critique_signals = _critique_quality_score(openai_critique)
        mistral_critique_score, mistral_critique_signals = _critique_quality_score(mistral_critique)
        if cfg.show_work:
            print(
                f"\n--- Round {round_idx + 1} critique quality ---\n"
                f"OpenAI: {openai_critique_score}/5 ({', '.join(openai_critique_signals) or 'no strong signals'})\n"
                f"Mistral: {mistral_critique_score}/5 ({', '.join(mistral_critique_signals) or 'no strong signals'})"
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            revision_futures: Dict[str, concurrent.futures.Future[str]] = {}
            if openai_client:
                revision_futures["openai"] = pool.submit(
                    openai_response,
                    openai_client,
                    cfg.openai_model,
                    f"{base_question}\n\nYour prior answer:\n{openai_current}\n\n"
                    f"Critique from other assistant:\n{mistral_critique}\n\n{REVISION_PROMPT}",
                    SYSTEM_BASE,
                )
            if mistral_client:
                revision_futures["mistral"] = pool.submit(
                    mistral_response,
                    mistral_client,
                    cfg.mistral_model,
                    f"{base_question}\n\nYour prior answer:\n{mistral_current}\n\n"
                    f"Critique from other assistant:\n{openai_critique}\n\n{REVISION_PROMPT}",
                    SYSTEM_BASE,
                )
            if "openai" in revision_futures:
                openai_current = revision_futures["openai"].result()
            if "mistral" in revision_futures:
                mistral_current = revision_futures["mistral"].result()

        if cfg.show_work:
            print(f"\n--- Round {round_idx + 1} OpenAI revised ---\n", openai_current)
            print(f"\n--- Round {round_idx + 1} Mistral revised ---\n", mistral_current)

        rounds.append(
            {
                "round": round_idx + 1,
                "openai_critique": openai_critique,
                "mistral_critique": mistral_critique,
                "openai_critique_score": openai_critique_score,
                "mistral_critique_score": mistral_critique_score,
                "openai_revised": openai_current,
                "mistral_revised": mistral_current,
            }
        )
        completed_rounds += 1

        if cfg.auto_escalate and completed_rounds == base_rounds and cfg.max_auto_rounds > 0:
            escalate, reason = should_escalate_debate(
                openai_current,
                mistral_current,
                openai_critique,
                mistral_critique,
            )
            escalation_reason = reason
            if escalate:
                target_rounds = base_rounds + cfg.max_auto_rounds
                if cfg.show_work:
                    print(
                        f"\n--- Auto escalation triggered: {reason}. "
                        f"Running up to {target_rounds} total rounds. ---"
                    )
            elif cfg.show_work:
                print(f"\n--- Auto escalation not needed: {reason}. ---")
        elif not cfg.auto_escalate:
            escalation_reason = "Auto escalation disabled"

    final_answer = synthesize(
        cfg,
        openai_client,
        mistral_client,
        question,
        openai_current,
        mistral_current,
    )

    return {
        "question": question,
        "openai_model": cfg.openai_model,
        "mistral_model": cfg.mistral_model,
        "judge": cfg.judge,
        "openai_initial": openai_initial,
        "mistral_initial": mistral_initial,
        "openai_critique": openai_critique,
        "mistral_critique": mistral_critique,
        "openai_critique_score": openai_critique_score,
        "mistral_critique_score": mistral_critique_score,
        "openai_revised": openai_current,
        "mistral_revised": mistral_current,
        "rounds": rounds,
        "auto_escalation_reason": escalation_reason,
        "rounds_run": completed_rounds,
        "budget_fast": budget_fast,
        "final_answer": final_answer,
    }


def save_run(payload: Dict[str, Any]) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = RUNS_DIR / f"run_{timestamp}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dual AI debate runner")
    parser.add_argument("--question", help="Question text. If omitted, you will be prompted.")
    parser.add_argument("--openai-model", default="gpt-5.2")
    parser.add_argument("--mistral-model", default="mistral-large-2512")
    parser.add_argument("--judge", choices=["openai", "mistral", "none"], default="openai")
    parser.add_argument("--mic", action="store_true", help="Use microphone input (OpenAI transcription).")
    parser.add_argument(
        "--mic-edit",
        action="store_true",
        help="After transcription, allow editing/overriding the question.",
    )
    parser.add_argument("--mic-seconds", type=int, default=8)
    parser.add_argument("--speak", action="store_true", help="Generate spoken audio for final answer via OpenAI.")
    parser.add_argument("--voice", default="coral")
    parser.add_argument("--tts-model", default="gpt-4o-mini-tts")
    parser.add_argument("--web", action="store_true", help="Launch a simple local web UI.")
    parser.add_argument("--cli", action="store_true", help="Force CLI mode (skip the web UI).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--open-browser", action="store_true", help="Open the web UI in your default browser.")
    parser.add_argument("--no-save", action="store_true", help="Do not save run output to runs/.")
    parser.add_argument("--show-work", action="store_true", help="Print intermediate steps.")
    parser.add_argument(
        "--debate-rounds",
        type=int,
        default=1,
        help="Number of critique/revision rounds between models.",
    )
    parser.add_argument(
        "--no-auto-escalate",
        action="store_true",
        help="Disable automatic extra rounds when model disagreement is detected.",
    )
    parser.add_argument(
        "--max-auto-rounds",
        type=int,
        default=1,
        help="Maximum additional rounds added when auto-escalation triggers.",
    )
    parser.add_argument(
        "--disable-recommendation-mode",
        action="store_true",
        help="Disable decision-oriented framing in model prompts.",
    )
    return parser.parse_args()


def prompt_multiline(prompt: str) -> str:
    print(prompt)
    print("(Finish by entering a blank line)")
    lines: List[str] = []
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        line = line.rstrip("\n")
        if line == "":
            break
        lines.append(line)
    return "\n".join(lines).strip()

def load_persistent_memory() -> List[Dict[str, str]]:
    if not MEMORY_PATH.exists():
        return []
    try:
        data = json.loads(MEMORY_PATH.read_text(encoding="utf-8"))
        items = data.get("turns", [])
        if isinstance(items, list):
            return [item for item in items if isinstance(item, dict)]
    except Exception:
        return []
    return []


def save_persistent_memory(turns: List[Dict[str, str]]) -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"turns": turns[-MAX_PERSISTENT_TURNS:]}
    MEMORY_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def format_history(turns: List[Dict[str, str]]) -> str:
    lines: List[str] = []
    for turn in turns:
        question = turn.get("question", "").strip()
        answer = turn.get("answer", "").strip()
        if question:
            lines.append(f"User: {question}")
        if answer:
            lines.append(f"Assistant: {answer}")
    return "\n".join(lines).strip()


def trim_history_for_context(turns: List[Dict[str, str]], char_budget: int) -> List[Dict[str, str]]:
    kept: List[Dict[str, str]] = []
    used = 0
    for turn in reversed(turns):
        q = turn.get("question", "").strip()
        a = turn.get("answer", "").strip()
        turn_chars = len(q) + len(a) + 20
        if kept and used + turn_chars > char_budget:
            break
        if turn_chars > char_budget and not kept:
            kept.append({"question": q[: max(0, char_budget // 2)], "answer": a[: max(0, char_budget // 2)]})
            break
        kept.append(turn)
        used += turn_chars
    kept.reverse()
    return kept


def run_web(cfg: Config, host: str, port: int, open_browser: bool) -> None:
    sessions: Dict[str, List[Dict[str, str]]] = {}

    class Handler(BaseHTTPRequestHandler):
        server_version = "DualAIWeb/1.0"

        def _send_json(
            self,
            payload: Dict[str, Any],
            status: int = HTTPStatus.OK,
            session_id: Optional[str] = None,
        ) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if session_id:
                self.send_header("Set-Cookie", f"dual_ai_session={session_id}; Path=/; HttpOnly")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: str, session_id: Optional[str] = None) -> None:
            body = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if session_id:
                self.send_header("Set-Cookie", f"dual_ai_session={session_id}; Path=/; HttpOnly")
            self.end_headers()
            self.wfile.write(body)

        def _get_session_id(self) -> Optional[str]:
            cookie = self.headers.get("Cookie", "")
            for part in cookie.split(";"):
                part = part.strip()
                if part.startswith("dual_ai_session="):
                    return part.split("=", 1)[1]
            return None

        def _ensure_session(self) -> str:
            session_id = self._get_session_id()
            if session_id and session_id in sessions:
                return session_id
            session_id = uuid.uuid4().hex
            sessions[session_id] = []
            return session_id

        def do_GET(self) -> None:  # noqa: N802 - stdlib naming
            if self.path == "/":
                session_id = self._ensure_session()
                self._send_html(WEB_HTML, session_id=session_id)
                return
            if self.path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return
            if self.path.startswith("/audio/"):
                file_name = self.path.removeprefix("/audio/")
                audio_path = RUNS_DIR / file_name
                if not audio_path.exists():
                    self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
                    return
                data = audio_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

        def do_POST(self) -> None:  # noqa: N802 - stdlib naming
            if self.path != "/ask":
                self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
                return
            session_id = self._ensure_session()
            request_started = time.perf_counter()
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                payload = json.loads(raw) if raw else {}
                question = str(payload.get("question", "")).strip()
                speak = bool(payload.get("speak", False))
                mode = str(payload.get("mode", "budget")).strip().lower()
            except Exception as exc:
                self._send_json(
                    {"error": f"Invalid request: {exc}"},
                    status=HTTPStatus.BAD_REQUEST,
                    session_id=session_id,
                )
                return

            if not question:
                self._send_json(
                    {"error": "Question cannot be empty."},
                    status=HTTPStatus.BAD_REQUEST,
                    session_id=session_id,
                )
                return

            try:
                print(f"[web] ask mode={mode} chars={len(question)}", flush=True)
                persistent_turns = load_persistent_memory()
                session_turns = sessions.get(session_id, [])
                history = (persistent_turns + session_turns)[-MAX_PERSISTENT_TURNS:]
                history = trim_history_for_context(history, MAX_CONTEXT_CHARS)
                context = format_history(history)
                if context:
                    full_question = f"Conversation so far:\n{context}\n\nNew question:\n{question}"
                else:
                    full_question = question

                budget_fast = mode != "quality"
                if mode == "quality":
                    quality_openai_model = os.getenv("OPENAI_QUALITY_MODEL", "gpt-5.2")
                    quality_mistral_model = os.getenv("MISTRAL_QUALITY_MODEL", "mistral-small-latest")
                    quality_debate_rounds = max(2, int(os.getenv("QUALITY_DEBATE_ROUNDS", "2")))
                    quality_max_auto = max(2, int(os.getenv("QUALITY_MAX_AUTO_ROUNDS", "2")))
                    debate_cfg = replace(
                        cfg,
                        openai_model=quality_openai_model,
                        mistral_model=quality_mistral_model,
                        debate_rounds=quality_debate_rounds,
                        auto_escalate=True,
                        max_auto_rounds=quality_max_auto,
                    )
                else:
                    budget_openai_model = os.getenv("OPENAI_BUDGET_MODEL", "gpt-4o-mini")
                    budget_mistral_model = os.getenv("MISTRAL_BUDGET_MODEL", "mistral-small-latest")
                    budget_judge = "openai" if cfg.openai_api_key else cfg.judge
                    debate_cfg = replace(
                        cfg,
                        openai_model=budget_openai_model,
                        mistral_model=budget_mistral_model,
                        judge=budget_judge,
                        debate_rounds=1,
                        auto_escalate=True,
                        max_auto_rounds=1,
                    )

                result = run_debate(debate_cfg, full_question, budget_fast=budget_fast)
            except Exception as exc:
                print(f"[web] ask failed: {exc}", flush=True)
                print(traceback.format_exc(), flush=True)
                self._send_json(
                    {"error": str(exc), "error_type": type(exc).__name__},
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                    session_id=session_id,
                )
                return

            if cfg.save:
                try:
                    save_run(result)
                except Exception:
                    print("[web] warning: failed to save run output", flush=True)

            turn = {"question": question, "answer": result["final_answer"]}
            sessions.setdefault(session_id, []).append(turn)
            sessions[session_id] = sessions[session_id][-MAX_SESSION_TURNS:]
            save_persistent_memory(persistent_turns + [turn])

            audio_url = None
            if speak:
                if not cfg.openai_api_key:
                    self._send_json(
                        {"error": "Speak requires OPENAI_API_KEY."},
                        status=HTTPStatus.BAD_REQUEST,
                        session_id=session_id,
                    )
                    return
                openai_client, _ = ensure_clients(cfg)
                audio_path = speak_openai(
                    openai_client,
                    result["final_answer"],
                    cfg.tts_model,
                    cfg.tts_voice,
                )
                audio_url = f"/audio/{audio_path.name}"

            elapsed_ms = int((time.perf_counter() - request_started) * 1000)
            self._send_json(
                {
                    "final_answer": result["final_answer"],
                    "result": result,
                    "audio_url": audio_url,
                    "mode": mode,
                    "elapsed_ms": elapsed_ms,
                },
                session_id=session_id,
            )
            print(
                "[web] ask done "
                f"mode={mode} rounds={result.get('rounds_run', '?')} "
                f"elapsed_ms={elapsed_ms}",
                flush=True,
            )

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[web] {self.address_string()} - {fmt % args}")

    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}/"
    print(f"Web UI running at {url}")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


WEB_HTML = """<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Dual AI Debate Runner</title>
    <style>
      :root {
        color-scheme: light;
        --bg: #0b0d12;
        --card: #141824;
        --muted: #9aa3b2;
        --text: #eef1f7;
        --accent: #ffd166;
        --accent-2: #7bdff2;
        --border: #283044;
        --shadow: rgba(0, 0, 0, 0.35);
      }
      * { box-sizing: border-box; }
      body {
        margin: 0;
        min-height: 100vh;
        font-family: "Space Grotesk", "Segoe UI", system-ui, sans-serif;
        color: var(--text);
        background: radial-gradient(circle at top, #1b2030, #0b0d12 55%);
        display: grid;
        place-items: center;
        padding: 32px 16px;
      }
      .app {
        width: min(900px, 100%);
        background: linear-gradient(145deg, #171c2b, #111522);
        border: 1px solid var(--border);
        box-shadow: 0 24px 48px var(--shadow);
        border-radius: 20px;
        overflow: hidden;
      }
      header {
        padding: 28px 32px 12px;
        border-bottom: 1px solid var(--border);
      }
      h1 {
        margin: 0 0 8px;
        font-size: clamp(1.6rem, 2.8vw, 2.4rem);
        letter-spacing: -0.02em;
      }
      p {
        margin: 0;
        color: var(--muted);
      }
      main {
        display: grid;
        gap: 20px;
        padding: 24px 32px 32px;
      }
      textarea {
        width: 100%;
        min-height: 150px;
        background: #0f1320;
        color: var(--text);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 16px;
        font-size: 1rem;
        resize: vertical;
      }
      .actions {
        display: flex;
        flex-wrap: wrap;
        gap: 12px;
        align-items: center;
      }
      button {
        border: none;
        padding: 12px 20px;
        border-radius: 999px;
        background: linear-gradient(120deg, var(--accent), #ff9f1c);
        color: #1b1b1b;
        font-weight: 600;
        cursor: pointer;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
      }
      button:hover { transform: translateY(-1px); box-shadow: 0 10px 20px rgba(255, 209, 102, 0.25); }
      button:disabled {
        cursor: not-allowed;
        opacity: 0.6;
        transform: none;
        box-shadow: none;
      }
      .status {
        color: var(--accent-2);
        font-weight: 600;
      }
      .panel {
        background: #0f1320;
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 18px;
        min-height: 120px;
        white-space: pre-wrap;
      }
      .thread {
        display: grid;
        gap: 12px;
      }
      .bubble {
        padding: 14px 16px;
        border-radius: 16px;
        border: 1px solid var(--border);
        background: #0f1320;
        white-space: pre-wrap;
      }
      .bubble.user {
        border-color: rgba(255, 209, 102, 0.45);
        background: rgba(255, 209, 102, 0.08);
      }
      .bubble.assistant {
        border-color: rgba(123, 223, 242, 0.4);
        background: rgba(123, 223, 242, 0.08);
      }
      .grid {
        display: grid;
        gap: 16px;
      }
      .step {
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 16px;
        background: #0e121d;
      }
      .step h3 {
        margin: 0 0 10px;
        font-size: 1rem;
        color: var(--accent);
      }
      details {
        border: 1px dashed var(--border);
        border-radius: 12px;
        padding: 12px 16px;
        color: var(--muted);
      }
      summary {
        cursor: pointer;
        font-weight: 600;
        color: var(--text);
      }
      @media (max-width: 640px) {
        header, main { padding: 20px; }
      }
    </style>
  </head>
  <body>
    <div class="app">
      <header>
        <h1>Dual AI Debate Runner</h1>
        <p>Ask a question. The two models will debate, synthesize a final answer, and remember recent context.</p>
      </header>
      <main>
        <textarea id="question" placeholder="Type your question here..."></textarea>
        <div class="actions">
          <button id="ask">Ask the models</button>
          <label style="display: inline-flex; gap: 8px; align-items: center; color: var(--muted);">
            Mode
            <select id="mode" style="background:#0f1320;color:var(--text);border:1px solid var(--border);border-radius:10px;padding:6px 8px;">
              <option value="budget" selected>Budget</option>
              <option value="quality">Quality</option>
            </select>
          </label>
          <label style="display: inline-flex; gap: 8px; align-items: center; color: var(--muted);">
            <input id="speak" type="checkbox" />
            Read out loud
          </label>
          <span class="status" id="status"></span>
        </div>
        <div class="thread" id="thread"></div>
        <div class="panel" id="answer">Final answer will appear here.</div>
        <div class="panel" id="meta">Diagnostics will appear here.</div>
        <details id="details">
          <summary>Show model interaction</summary>
          <div class="grid">
            <div class="step">
              <h3>OpenAI initial</h3>
              <div class="panel" id="openai-initial"></div>
            </div>
            <div class="step">
              <h3>Mistral initial</h3>
              <div class="panel" id="mistral-initial"></div>
            </div>
            <div class="step">
              <h3>OpenAI critique</h3>
              <div class="panel" id="openai-critique"></div>
            </div>
            <div class="step">
              <h3>Mistral critique</h3>
              <div class="panel" id="mistral-critique"></div>
            </div>
            <div class="step">
              <h3>OpenAI revised</h3>
              <div class="panel" id="openai-revised"></div>
            </div>
            <div class="step">
              <h3>Mistral revised</h3>
              <div class="panel" id="mistral-revised"></div>
            </div>
          </div>
        </details>
      </main>
    </div>
    <script>
      const askBtn = document.getElementById("ask");
      const questionEl = document.getElementById("question");
      const statusEl = document.getElementById("status");
      const answerEl = document.getElementById("answer");
      const metaEl = document.getElementById("meta");
      const detailsEl = document.getElementById("details");
      const threadEl = document.getElementById("thread");
      const speakEl = document.getElementById("speak");
      const modeEl = document.getElementById("mode");
      const openaiInitialEl = document.getElementById("openai-initial");
      const mistralInitialEl = document.getElementById("mistral-initial");
      const openaiCritiqueEl = document.getElementById("openai-critique");
      const mistralCritiqueEl = document.getElementById("mistral-critique");
      const openaiRevisedEl = document.getElementById("openai-revised");
      const mistralRevisedEl = document.getElementById("mistral-revised");
      const history = [];

      const renderHistory = () => {
        threadEl.innerHTML = "";
        history.forEach((item) => {
          const div = document.createElement("div");
          div.className = "bubble " + item.role;
          div.textContent = item.text;
          threadEl.appendChild(div);
        });
      };

      const setBusy = (busy, text) => {
        askBtn.disabled = busy;
        statusEl.textContent = text || "";
      };

      askBtn.addEventListener("click", async () => {
        let timeoutMs = 90000;
        const question = questionEl.value.trim();
        if (!question) {
          statusEl.textContent = "Please enter a question.";
          return;
        }
        setBusy(true, "Working...");
        answerEl.textContent = "";
        metaEl.textContent = "Submitting request...";
        openaiInitialEl.textContent = "";
        mistralInitialEl.textContent = "";
        openaiCritiqueEl.textContent = "";
        mistralCritiqueEl.textContent = "";
        openaiRevisedEl.textContent = "";
        mistralRevisedEl.textContent = "";
        detailsEl.open = false;
        try {
          setBusy(true, "Waiting for model responses...");
          const controller = new AbortController();
          timeoutMs = (modeEl.value === "quality" ? 420000 : 90000) + (speakEl.checked ? 60000 : 0);
          const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
          const res = await fetch("/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ question, speak: speakEl.checked, mode: modeEl.value }),
            signal: controller.signal,
          });
          clearTimeout(timeoutId);
          const payload = await res.json();
          if (!res.ok) {
            const errorType = payload.error_type ? ` (${payload.error_type})` : "";
            throw new Error((payload.error || "Request failed.") + errorType);
          }
          answerEl.textContent = payload.final_answer || "(no answer)";
          history.push({ role: "user", text: question });
          history.push({ role: "assistant", text: payload.final_answer || "(no answer)" });
          renderHistory();
          const result = payload.result || {};
          openaiInitialEl.textContent = result.openai_initial || "";
          mistralInitialEl.textContent = result.mistral_initial || "";
          openaiCritiqueEl.textContent = result.openai_critique || "";
          mistralCritiqueEl.textContent = result.mistral_critique || "";
          openaiRevisedEl.textContent = result.openai_revised || "";
          mistralRevisedEl.textContent = result.mistral_revised || "";
          if (payload.audio_url) {
            const audio = new Audio(payload.audio_url);
            audio.play().catch(() => {});
          }
          const roundsRun = result.rounds_run || 0;
          const modeLabel = (payload.mode || modeEl.value || "budget").toLowerCase();
          const elapsedMs = payload.elapsed_ms || 0;
          const esc = result.auto_escalation_reason || "n/a";
          const budgetFast = !!result.budget_fast;
          const openaiModel = result.openai_model || "n/a";
          const mistralModel = result.mistral_model || "n/a";
          const judgeModel = result.judge || "n/a";
          const openaiCritScore = result.openai_critique_score ?? "n/a";
          const mistralCritScore = result.mistral_critique_score ?? "n/a";
          metaEl.textContent =
            `Mode: ${modeLabel}\n` +
            `Budget fast path: ${budgetFast ? "on" : "off"}\n` +
            `OpenAI model: ${openaiModel}\n` +
            `Mistral model: ${mistralModel}\n` +
            `Judge: ${judgeModel}\n` +
            `Critique quality: OpenAI ${openaiCritScore}/5, Mistral ${mistralCritScore}/5\n` +
            `Rounds run: ${roundsRun}\n` +
            `Elapsed: ${elapsedMs} ms\n` +
            `Escalation: ${esc}`;
          setBusy(false, `Done (${modeLabel}, ${roundsRun} round${roundsRun === 1 ? "" : "s"}).`);
        } catch (err) {
          setBusy(false, "");
          const msg = err && err.name === "AbortError"
            ? `Request timed out after ${Math.round(timeoutMs / 1000)}s. Try Budget mode, turn off Read out loud, or shorten the question.`
            : (err && err.message ? err.message : String(err));
          answerEl.textContent = "Error: " + msg;
          metaEl.textContent = "Last request failed. Check terminal logs for stack trace.";
        }
      });
    </script>
  </body>
</html>
"""


def main() -> None:
    args = parse_args()
    cfg = load_config(args)

    if args.web or not args.cli:
        run_web(cfg, args.host, args.port, args.open_browser)
        return

    question = args.question

    if cfg.mic:
        if not cfg.openai_api_key:
            raise RuntimeError("Microphone input requires OPENAI_API_KEY for transcription.")
        openai_client, _ = ensure_clients(cfg)
        audio_path = record_microphone(cfg.mic_seconds)
        question = transcribe_openai(openai_client, audio_path)
        print(f"\nTranscribed question:\n{question}\n")

        if args.mic_edit:
            updated = prompt_multiline("Edit or replace the question (leave blank to keep):")
            if updated:
                question = updated

    if not question:
        question = input("Enter your question: ").strip()

    if not question:
        raise RuntimeError("Question cannot be empty.")

    result = run_debate(cfg, question)
    if cfg.save:
        path = save_run(result)
        print(f"Saved run: {path}")

    print("\n=== Final Answer ===\n")
    print(result["final_answer"])

    if cfg.speak:
        if not cfg.openai_api_key:
            raise RuntimeError("Speak requires OPENAI_API_KEY.")
        openai_client, _ = ensure_clients(cfg)
        audio_path = speak_openai(openai_client, result["final_answer"], cfg.tts_model, cfg.tts_voice)
        print(f"\nSaved audio: {audio_path}")
        open_audio(audio_path)

if __name__ == "__main__":
    main()
