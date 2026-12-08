"""Style DNA: a persistent, versioned profile of how the user's videos should look.

A profile lives at ``<styles_dir>/<name>/profile.yaml`` and is bumped to a new
version on every change, with the previous version kept in ``history/``. The
profile is built from three inputs, in whatever order the user supplies them:

- verbatim written instructions (``style import``) — stored exactly as given;
- reference videos/images/audio (``style analyze``), probed with ffprobe and,
  when a vision model is available, looked at;
- manual edits of the YAML.

Nothing about the final look is hard-coded anywhere in the studio: until a
profile exists, the only visual instruction is shortgen's own default style
line, and every agent prompt says so. The user's later production blueprint
will fill these sections; the system just carries them.
"""

from __future__ import annotations

import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from shortgen.domain.models import FrozenModel
from shortgen.errors import ShortgenError
from shortgen.studio.llm import ChatMessage, LLMClient, image_file_to_base64
from shortgen.studio.pipeline_probe import (
    AudioProbe,
    VideoProbe,
    probe_audio,
    probe_video,
    sample_frames,
)

log = logging.getLogger(__name__)

PROFILE_NAME = "profile.yaml"
HISTORY_DIR = "history"
DEFAULT_STYLES_DIR = "styles"


class VisualStyle(FrozenModel):
    """How every frame should look."""

    style: str = ""
    palette: str = ""
    grading: str = ""
    aspect: str = "9:16"


class MotionStyle(FrozenModel):
    """How the camera and cuts behave."""

    camera_moves: list[str] = Field(default_factory=list)
    transitions: str = ""
    motion_prompt: str = ""
    typical_scene_s: float | None = None


class CaptionStyle(FrozenModel):
    """On-screen text rules."""

    font: str = ""
    uppercase: bool | None = None
    position: str = ""
    highlight: str = ""


class AudioStyle(FrozenModel):
    """Voice, music and sound design."""

    voice: str = ""
    music: str = ""
    sfx: str = ""
    reference_audio: list[str] = Field(default_factory=list)


class StructureStyle(FrozenModel):
    """Story shape and pacing."""

    scene_format: str = ""
    hook_rule: str = ""
    target_duration_s: int | None = None
    words_per_minute: int = 150


class StyleProfile(FrozenModel):
    """The complete, versioned look of the channel."""

    name: str
    version: int = 1
    visual: VisualStyle = VisualStyle()
    motion: MotionStyle = MotionStyle()
    captions: CaptionStyle = CaptionStyle()
    audio: AudioStyle = AudioStyle()
    structure: StructureStyle = StructureStyle()
    #: The user's own production instructions, verbatim, newest last.
    raw_instructions: list[str] = Field(default_factory=list)
    #: What reference analysis found, with the sources that produced it.
    reference_notes: list[str] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def prompt_block(self) -> str:
        """Everything relevant to writing prompts, as one text block.

        Empty sections are omitted, so an unfilled profile adds nothing and
        cannot smuggle in assumptions.
        """
        facts: list[tuple[str, str]] = [
            ("visual style", self.visual.style),
            ("palette", self.visual.palette),
            ("colour grading", self.visual.grading),
            ("transitions", self.motion.transitions),
            (
                "camera vocabulary",
                ", ".join(self.motion.camera_moves) if self.motion.camera_moves else "",
            ),
            ("caption font", self.captions.font),
            ("hook rule", self.structure.hook_rule),
            ("scene format", self.structure.scene_format),
        ]
        lines = [f"{label}: {value}" for label, value in facts if value]
        if self.captions.uppercase is not None:
            lines.append(f"captions uppercase: {self.captions.uppercase}")
        lines.extend(f"user instruction (verbatim): {item}" for item in self.raw_instructions)
        return "\n".join(lines)


class StyleStore:
    """Creates, loads, versions and analyses style profiles."""

    def __init__(self, styles_dir: Path) -> None:
        self._root = styles_dir

    def create(self, name: str) -> StyleProfile:
        """A new, empty profile; refuses to overwrite an existing one."""
        directory = self._dir(name)
        if (directory / PROFILE_NAME).is_file():
            raise ShortgenError(f"style '{name}' already exists at {directory}")
        profile = StyleProfile(name=name)
        self._save(profile)
        return profile

    def load(self, name: str) -> StyleProfile:
        """Read one profile, with a clear error when it does not exist."""
        path = self._dir(name) / PROFILE_NAME
        if not path.is_file():
            known = ", ".join(self.list_styles()) or "none"
            raise ShortgenError(f"no style named '{name}' (existing styles: {known})")
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return StyleProfile.model_validate(data)

    def list_styles(self) -> list[str]:
        """Names of every stored profile."""
        if not self._root.is_dir():
            return []
        return sorted(
            child.name for child in self._root.iterdir() if (child / PROFILE_NAME).is_file()
        )

    def import_instructions(self, name: str, text: str) -> StyleProfile:
        """Append the user's written instructions verbatim and bump the version."""
        profile = self.load(name)
        instructions = [block.strip() for block in text.split("\n\n") if block.strip()]
        return self._save(
            profile.model_copy(
                update={
                    "raw_instructions": profile.raw_instructions + instructions,
                    "updated_at": datetime.now(UTC),
                }
            )
        )

    def update(self, name: str, changes: dict[str, Any]) -> StyleProfile:
        """Merge a partial update into one section or the top level."""
        profile = self.load(name)
        data = profile.model_dump(mode="json")
        for key, value in changes.items():
            if key in {"visual", "motion", "captions", "audio", "structure"}:
                data[key] = {**data.get(key, {}), **value}
            else:
                data[key] = value
        data["updated_at"] = datetime.now(UTC)
        return self._save(StyleProfile.model_validate(data))

    def analyze_references(
        self,
        name: str,
        references: list[Path],
        llm: LLMClient,
    ) -> StyleProfile:
        """Probe reference files and fold what they show into the profile.

        Videos are probed with ffprobe (duration, fps, size) and sampled into
        frames for the vision model; images go straight to it; audio is
        probed for duration and loudness. Findings land in the profile's
        structured sections and in ``reference_notes``. Without a vision
        model, only measurable facts are extracted, and the profile says so.
        """
        profile = self.load(name)
        probes: list[str] = []
        vision_images: list[str] = []
        for reference in references:
            suffix = reference.suffix.lower()
            if suffix in {".mp4", ".mov", ".webm", ".mkv", ".m4v"}:
                probe = probe_video(reference)
                probes.append(_video_note(reference, probe))
                frames = sample_frames(reference, count=6)
                vision_images.extend(frames)
            elif suffix in {".png", ".jpg", ".jpeg", ".webp"}:
                vision_images.append(image_file_to_base64(reference))
                probes.append(f"image reference: {reference.name}")
            elif suffix in {".wav", ".mp3", ".m4a", ".aac"}:
                audio = probe_audio(reference)
                probes.append(_audio_note(reference, audio))
                profile = profile.model_copy(
                    update={
                        "audio": profile.audio.model_copy(
                            update={
                                "reference_audio": [
                                    *profile.audio.reference_audio,
                                    reference.name,
                                ]
                            }
                        )
                    }
                )
        findings: list[str] = []
        if vision_images and llm.supports_vision:
            findings = self._vision_analysis(llm, probes, vision_images)
        elif vision_images:
            findings.append(
                "vision analysis skipped: the configured LLM has no vision; "
                "only measured facts (durations, fps, resolution) were recorded"
            )
        updated = profile.model_copy(
            update={
                "reference_notes": profile.reference_notes + probes + findings,
                "updated_at": datetime.now(UTC),
            }
        )
        if findings and llm.supports_vision:
            updated = self._apply_findings(llm, updated, findings)
        return self._save(updated)

    def _vision_analysis(self, llm: LLMClient, probes: list[str], images: list[str]) -> list[str]:
        """Ask the vision model what the references look and feel like."""
        response = llm.chat(
            [
                ChatMessage(role="system", content=VISION_SYSTEM),
                ChatMessage(
                    role="user",
                    content="References (in order):\n" + "\n".join(probes),
                    images_base64=images[:8],
                ),
            ],
            agent="style",
            purpose="analyze_references",
            max_tokens=1200,
            temperature=0.3,
        )
        return [line.strip("- ") for line in response.content.splitlines() if line.strip()]

    def _apply_findings(
        self, llm: LLMClient, profile: StyleProfile, findings: list[str]
    ) -> StyleProfile:
        """One LLM call maps findings onto the profile's structured sections."""
        response = llm.complete_json(
            StyleUpdates,
            agent="style",
            purpose="structure_findings",
            system=(
                "You map style findings onto fixed sections of a style profile. Fill only "
                "sections the findings justify; leave everything else empty. Values are "
                "short, concrete directives."
            ),
            user="\n".join(findings),
            temperature=0.2,
        )
        changes: dict[str, Any] = {}
        for section in ("visual", "motion", "captions", "audio", "structure"):
            values: dict[str, Any] = getattr(response, section)
            non_empty = {key: value for key, value in values.items() if value not in ("", None, [])}
            if non_empty:
                changes[section] = non_empty
        if not changes:
            return profile
        merged = profile.model_dump(mode="json")
        for section, values in changes.items():
            merged[section] = {**merged[section], **values}
        merged["updated_at"] = datetime.now(UTC)
        return StyleProfile.model_validate(merged)

    def _save(self, profile: StyleProfile) -> StyleProfile:
        """Write the profile atomically and keep the previous version in history."""
        directory = self._dir(profile.name)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / PROFILE_NAME
        if path.is_file():
            history = directory / HISTORY_DIR
            history.mkdir(exist_ok=True)
            previous = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            snapshot = history / f"v{previous.get('version', 1)}.yaml"
            if not snapshot.is_file():
                shutil.copyfile(path, snapshot)
        data = json_ready(profile.model_dump(mode="json"))
        data["version"] = profile.version + (1 if path.is_file() else 0)
        atomic = path.with_name(f".{PROFILE_NAME}.tmp")
        atomic.write_text(
            yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        atomic.replace(path)
        return StyleProfile.model_validate(data)

    def _dir(self, name: str) -> Path:
        if not name or "/" in name or name.startswith("."):
            raise ShortgenError(f"invalid style name: {name!r}")
        return self._root / name


def json_ready(data: dict[str, Any]) -> dict[str, Any]:
    """Convert datetimes to strings so YAML can serialise them."""
    return {
        key: value.isoformat() if hasattr(value, "isoformat") else value
        for key, value in data.items()
    }


def _video_note(path: Path, probe: VideoProbe) -> str:
    return (
        f"video {path.name}: {probe.duration_s:.1f}s, {probe.width}x{probe.height}, "
        f"{probe.fps:.2f} fps, aspect {probe.aspect}"
    )


def _audio_note(path: Path, audio: AudioProbe) -> str:
    return f"audio {path.name}: {audio.duration_s:.1f}s, mean volume {audio.mean_volume_db} dB"


VISION_SYSTEM = (
    "You analyse short-video references to extract an editing and visual style. "
    "Describe concretely: scene sequencing and typical shot length, caption style "
    "(font weight, case, position, colour), transitions, colour grading and palette, "
    "camera movement, pacing, sound design if inferable, and overall storytelling "
    "approach. Return one line per finding, each starting with a lowercase keyword "
    "like 'captions:' or 'pacing:'. No preamble."
)


class StyleUpdates(BaseModel):
    """What the findings map onto; every field optional and empty by default."""

    visual: dict[str, Any] = Field(default_factory=dict)
    motion: dict[str, Any] = Field(default_factory=dict)
    captions: dict[str, Any] = Field(default_factory=dict)
    audio: dict[str, Any] = Field(default_factory=dict)
    structure: dict[str, Any] = Field(default_factory=dict)
