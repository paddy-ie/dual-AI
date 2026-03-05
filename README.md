# Dual AI Debate Runner

Dual AI Debate Runner is a Python project where two AI models answer the same question, critique each other, revise, and then produce a single judged recommendation.

This is built as a practical demo of AI-to-AI reasoning for real queries.

## Features

- Side-by-side reasoning with OpenAI + Mistral
- Structured critique and revision rounds
- Judge step that produces one final recommendation
- Optional auto-escalation when models disagree
- CLI mode and local Web UI mode
- Optional microphone capture + transcription
- Optional text-to-speech output for the final answer
- Session and persistent memory support

## Requirements

- Python 3.10+
- OpenAI API key
- Mistral API key

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional voice dependencies:

```powershell
pip install -r requirements-voice.txt
```

Create your local env file:

```powershell
Copy-Item .env.example .env
```

Then edit `.env`:

```env
OPENAI_API_KEY=your_openai_api_key_here
MISTRAL_API_KEY=your_mistral_api_key_here
```

## Run

Web UI (default experience):

```powershell
python -m dual_ai.app --web --open-browser
```

CLI mode:

```powershell
python -m dual_ai.app --cli --question "What is the best way to learn Rust?"
```

Show intermediate debate steps:

```powershell
python -m dual_ai.app --show-work
```

Manual multi-round debate:

```powershell
python -m dual_ai.app --debate-rounds 3 --show-work
```

Microphone mode:

```powershell
python -m dual_ai.app --mic --mic-seconds 10
```

Speak final answer aloud:

```powershell
python -m dual_ai.app --speak --voice coral
```

## Notes

- If only one API key is set, the other model is skipped.
- Runs and memory are written under `runs/`.
- Use `--no-save` to skip writing run files.
- Default mode is recommendation-oriented. Disable with `--disable-recommendation-mode`.

## Security

- Never commit your real `.env` file.
- If keys were ever exposed, rotate them immediately in provider dashboards.

## License

MIT (see `LICENSE`).
