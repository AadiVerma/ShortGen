# The Studio

The studio is the autonomous layer on top of shortgen's pipeline. You give it a
**topic**; agents research it, design a story, write the script, storyboard every
scene, produce the video, **evaluate the result independently**, reject what is
not good enough, regenerate only the rejected parts, and repeat — until the work
is approved or the system honestly stops and asks you to decide.

```
                    ┌────────────────────────────────────────────────┐
 topic ────────────►│ Research ──► Analysis ──► Story ──► Storyboard │
                    │    ▲                                   │       │
                    │    │                                   ▼       │
                    │    │                        Production (shortgen)│
                    │    │                                   │       │
                    │    │                                   ▼       │
                    │    └──── Revision ◄──── Evaluator ◄──┘        │
                    │                    │                          │
                    │            approve ─┤─ reject ─► revise        │
                    └────────────────────┼──────────────────────────┘
                                         ▼
                                 output/final.mp4 (+ studio/ artifacts)
```

## The agents

| Agent | Input → output | File |
|---|---|---|
| **Research** | topic → `ResearchDossier`: sourced claims, timeline, conflicts, open questions | `studio/research.py` |
| **Analysis** | dossier → `StoryBlueprint`: angle, conflict, stakes, beats, load-bearing claims | `studio/analysis.py` |
| **Story** | blueprint + dossier → `ScriptDocument`: one beat per scene, every fact citing a claim | `studio/story.py` |
| **Storyboard** | script → `Storyboard`: image prompts, camera moves, transitions, audio cues, continuity | `studio/storyboard.py` |
| **Production** | storyboard → the video: shortgen's plan/speech/align/image/video/subtitles/compose/render | shortgen pipeline |
| **Evaluator** | everything → `EvaluationReport`: technical checks, fact-check, story review, visual review, verdict | `studio/evaluator.py` |
| **Revision** | findings → minimal repair directives; routes each to its owning agent | `studio/revision.py` |
| **Orchestrator** | the loop: phases, rounds, budgets, escalation, resume | `studio/orchestrator.py` |

Every structured output is saved under `<project>/studio/artifacts/` and every
event (agent steps, LLM calls with token counts, search calls, findings,
verdicts) is appended to `<project>/studio/events.jsonl`.

## The evaluator is independent by construction

- It is a separate object with its own prompts; the creator never scores its
  own work.
- **Layer 1 — technical, pure code:** the final video is probed with
  ffprobe (shape, duration vs the narrated timeline), ffmpeg's
  `blackdetect`/`freezedetect` sweep the whole timeline, every scene's audio
  and image are checked, caption coverage is measured against the cues file.
- **Layer 2 — text reviews:** fact-checking every beat against its claims
  (an invented fact is a *critical* finding), story review against the
  blueprint, storyboard review for visual relevance and continuity.
- **Layer 3 — visual review:** frames are sampled at every scene's midpoint
  plus any suspicious span found by layer 1, and judged by a vision model for
  relevance, artifacts, stray text and style breaks. When no vision model is
  configured this layer is skipped and **marked as skipped**
  (`vision_reviewed: false`) — never faked.
- The verdict is mechanical: **any critical finding rejects**, otherwise the
  score (findings subtract points) must clear `studio.score_threshold`. A
  high score can never hide a critical error.

## Rejection, revision, and the limits

A rejected round produces `Findings` — each with a severity, a target
(scene id or artifact), a reason and a fix instruction. The revision agent
routes them without asking a model:

- research findings → re-research (and the whole creative chain restarts)
- script findings → rewrite **only** the named beats; the affected scenes are
  re-storyboarded to match the new narration
- storyboard findings → re-plan **only** the named scenes
- rendered-output findings → regenerate **only** those scenes
  (shortgen's content hashes keep everything else untouched)
- whole-video findings → forced re-render of the assembly stages

Then the pipeline re-runs for the affected scenes only, and the next
evaluation round starts. Limits, all in `configs/default.yaml` under
`studio:`:

- `max_rounds` (default 3): evaluation rounds before escalation
- `max_llm_calls` (default 250): a hard budget for the whole run
- `score_threshold` (default 75): the approval bar

When a limit is hit — or the evaluator finds something no agent can safely
repair — the run stops, `studio/ESCALATION.md` explains why and what to look
at, and the status becomes `needs_human`. You either fix the cause and resume
(`shortgen studio run <dir>`) or approve explicitly
(`shortgen studio approve <dir> --note "why"`).

## Runs are resumable

`<project>/studio/state.json` records every phase's status, the round counter
and the budget, and is written before and after every step. Restarting a run
reuses completed phases' saved artifacts and continues exactly where the
process stopped. Interrupting production is safe — shortgen's manifest does
the same thing one level down.

## Style DNA

How the videos should *look* is not hardcoded anywhere. Profiles live in
`styles/<name>/profile.yaml`, are versioned (with history), and are built
from three inputs:

```bash
shortgen studio style create --name my-style
shortgen studio style-import my-style my-production-rules.md   # stored verbatim
shortgen studio style-analyze my-style --ref reel.mp4 --ref voice.wav
shortgen studio style-show my-style
```

Reference videos are probed with ffprobe (duration, fps, size) and sampled
into frames for a vision model, which extracts caption style, grading,
pacing, transitions and storytelling approach into the profile's sections.
A project selects a profile with `SHORTGEN__STUDIO__STYLE_NAME=my-style` or
`--style my-style`; an empty profile contributes nothing to any prompt.

> Your exact production blueprint (scene format, storytelling rules, editing
> instructions) belongs in a Style DNA profile — import it verbatim and the
> studio will carry it into every agent prompt and the project config.

## The LLM

The studio agents need one LLM. Defaults to a local Ollama server with
`gemma3:4b` (text + vision, fits 16 GB):

```bash
ollama pull gemma3:4b
```

Or any OpenAI-compatible API — credentials only ever live in the environment:

```bash
export SHORTGEN__STUDIO__LLM__BACKEND=openai
export SHORTGEN__STUDIO__LLM__MODEL=glm-4.7        # any chat model
export STUDIO_LLM_BASE_URL=https://api.example.com/v1
export STUDIO_LLM_API_KEY=your-key
```

Answers are requested as JSON, extracted, validated against the agent's
schema, and on failure repaired by showing the model its own error — twice,
then the run fails honestly with the raw answer preserved.

## Research backends

Wikipedia (keyless) + DuckDuckGo by default; Tavily when `TAVILY_API_KEY` is
set. Every claim must cite at least one retrieved URL, and a second
"skeptic" pass re-reads each claim against the source texts and drops
anything it cannot trace — so the dossier cannot contain an invention.
If all backends fail, research stops the run rather than continuing without
sources.

## Running it

```bash
# topic in, evaluated video out (creates projects/<slug>/)
shortgen studio run --topic "the dyatlov pass incident" --style my-style

# or from a script you already trust; research verifies it instead
shortgen studio run --script my-script.md

# inspect
shortgen studio status projects/the-dyatlov-pass-incident
shortgen studio status projects/the-dyatlov-pass-incident --json
shortgen studio evaluate projects/the-dyatlov-pass-incident

# after an escalation
shortgen studio approve projects/the-dyatlov-pass-incident --note "good enough"

# resume or redo at any time
shortgen studio run projects/the-dyatlov-pass-incident
```

What you get in `projects/<slug>/`:

| Path | What it is |
|---|---|
| `output/final.mp4` | the video |
| `studio/state.json` | run state: phases, round, budget, verdict |
| `studio/events.jsonl` | every agent step, LLM call, search, finding |
| `studio/artifacts/research.json` | the sourced claims (the only allowed facts) |
| `studio/artifacts/analysis.json` | the story blueprint |
| `studio/artifacts/story.json` | the script, beats with claim citations |
| `studio/artifacts/storyboard.json` | every scene's visual plan |
| `studio/evaluations/round-N.json` | each evaluation: checks, findings, score, verdict |
| `studio/ESCALATION.md` | written when a human must decide |
| `script.md`, `config.yaml` | what production actually consumed |

## Configuration

Everything lives under `studio:` in [configs/default.yaml](../configs/default.yaml)
and follows the same override order as the rest of shortgen (project
config → `--config` → environment). `studio.story.max_beat_words` doubles as
the project's `planning.max_scene_words`, which is what keeps **one beat =
one scene** true end to end: the storyboard emits exactly one paragraph per
beat, and the evaluator would catch any drift as a failed check.

## What the foundation does and does not do

- **Done and tested:** the full loop above, with fake models + real ffmpeg in
  the test suite (approval on round 1, rejection → targeted revision →
  approval, escalation on repeated rejection, budget exhaustion, resume,
  vision review with real frames).
- **Run for real:** a complete studio run with local Ollama (`gemma3:4b`,
  text + vision) on the topic "how the crew of Apollo 13 made it home" —
  real Wikipedia research (grounded claims), blueprint, script, storyboard,
  a real ffmpeg render, then three evaluation rounds: the evaluator caught
  two fabricated facts in round 1 (critical), the revision loop rewrote
  exactly those beats, re-storyboarded and regenerated only those scenes;
  round 2 had zero critical findings; further rounds stayed under the score
  bar, so the run **escalated to a human** instead of looping — the
  escalation report, resume and explicit approval all exercised.
- **Lessons the smoke run baked into the code:** Ollama's small default
  context window silently truncated agent prompts (now `num_ctx: 16384`);
  the LLM skeptic was replaced by deterministic lexical grounding (a 4B
  judge is too weak to trust); claims cite source ids (S1, S2...) instead of
  URLs the model cannot copy faithfully; truncated model JSON is auto-closed
  and every failed attempt is reported, not hidden.
- **Not yet:** music and SFX generation (audio cues are planned and stored),
  reference-image character consistency (shortgen's IP-Adapter path), and the
  production blueprint you will provide next — the system is built to carry
  it, not to guess it.

A note on model size: a 4B local model writes acceptably and fact-checks
well as the *evaluator*, but it also invents dramatic details when writing —
which the harness caught every time. For production quality, point the
studio at a stronger model (`SHORTGEN__STUDIO__LLM__BACKEND=openai` +
`STUDIO_LLM_*` env vars) or accept a few more revision rounds locally.
