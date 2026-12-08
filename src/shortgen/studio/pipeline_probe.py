"""Small ffmpeg/ffprobe helpers the studio needs beyond shortgen's render path:
probing reference media and sampling frames for the evaluator's vision review.
All commands go through the same subprocess pattern as the rest of shortgen.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import subprocess
import tempfile
from math import gcd
from pathlib import Path

log = logging.getLogger(__name__)

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"


class ProbeError(RuntimeError):
    """An ffprobe/ffmpeg call failed."""


def _run(args: list[str], timeout: float = 120) -> subprocess.CompletedProcess[str]:
    """Run a local media tool and raise with its stderr when it fails."""
    try:
        result = subprocess.run(  # noqa: S603 - arguments are fixed, no shell
            args, capture_output=True, text=True, timeout=timeout, check=False
        )
    except FileNotFoundError as exc:
        raise ProbeError(f"{args[0]} is not installed") from exc
    if result.returncode != 0:
        raise ProbeError(f"{args[0]} failed: {result.stderr[-400:]}")
    return result


class VideoProbe:
    """Measured facts about one video file."""

    duration_s: float
    width: int
    height: int
    fps: float

    def __init__(self, duration_s: float, width: int, height: int, fps: float) -> None:
        self.duration_s = duration_s
        self.width = width
        self.height = height
        self.fps = fps

    @property
    def aspect(self) -> str:
        """``w:h`` reduced, e.g. ``9:16``."""
        divisor = gcd(self.width, self.height) or 1
        return f"{self.width // divisor}:{self.height // divisor}"


class AudioProbe:
    """Measured facts about one audio file."""

    def __init__(self, duration_s: float, mean_volume_db: float) -> None:
        self.duration_s = duration_s
        self.mean_volume_db = mean_volume_db


def probe_video(path: Path, ffprobe_bin: str = FFPROBE) -> VideoProbe:
    """Read duration, size and frame rate with ffprobe."""
    result = _run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate:format=duration",
            "-of",
            "json",
            str(path),
        ]
    )
    data = json.loads(result.stdout)
    stream = (data.get("streams") or [{}])[0]
    duration = float((data.get("format") or {}).get("duration") or 0.0)
    rate = str(stream.get("avg_frame_rate") or "30/1")
    numerator, _, denominator = rate.partition("/")
    fps = float(numerator) / float(denominator or 1) or 30.0
    return VideoProbe(
        duration_s=duration,
        width=int(stream.get("width", 0)),
        height=int(stream.get("height", 0)),
        fps=fps,
    )


def probe_audio(path: Path, ffprobe_bin: str = FFPROBE, ffmpeg_bin: str = FFMPEG) -> AudioProbe:
    """Read duration with ffprobe and mean loudness with ffmpeg's volumedetect."""
    result = _run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nokey=1:noprint_wrappers=1",
            str(path),
        ]
    )
    duration = float(result.stdout.strip() or 0.0)
    mean_db = -70.0
    try:
        loud = _run(
            [ffmpeg_bin, "-hide_banner", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"]
        )
        for line in loud.stderr.splitlines():
            if "mean_volume" in line:
                mean_db = float(line.split("mean_volume:")[1].replace("dB", "").strip())
                break
    except ProbeError:
        pass
    return AudioProbe(duration_s=duration, mean_volume_db=mean_db)


def sample_frames(
    path: Path, count: int = 6, ffmpeg_bin: str = FFMPEG, size: int = 640
) -> list[str]:
    """Sample evenly spaced frames and return them as base64 PNGs.

    Used for visual review of finished videos: representative frames of every
    scene plus any suspicious moments the technical pass flags.
    """
    probe = probe_video(path)
    frames: list[str] = []
    with tempfile.TemporaryDirectory(prefix="sgframes-") as tmp:
        tmp_dir = Path(tmp)
        for index in range(count):
            at = (index + 0.5) / count * probe.duration_s
            out = tmp_dir / f"frame-{index:02d}.png"
            try:
                _run(
                    [
                        ffmpeg_bin,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-ss",
                        f"{at:.3f}",
                        "-i",
                        str(path),
                        "-frames:v",
                        "1",
                        "-vf",
                        f"scale={size}:-2",
                        str(out),
                    ],
                    timeout=60,
                )
            except ProbeError as exc:
                log.warning("frame sample at %.2fs failed: %s", at, exc)
                continue
            if out.is_file():
                frames.append(base64.b64encode(out.read_bytes()).decode("ascii"))
    return frames


def frame_at(path: Path, at_s: float, ffmpeg_bin: str = FFMPEG, size: int = 640) -> str:
    """One frame at ``at_s`` as base64 PNG, or ``""`` when extraction fails."""
    with tempfile.TemporaryDirectory(prefix="sgframe-") as tmp:
        out = Path(tmp) / "frame.png"
        try:
            _run(
                [
                    ffmpeg_bin,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{max(0.0, at_s):.3f}",
                    "-i",
                    str(path),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale={size}:-2",
                    str(out),
                ],
                timeout=60,
            )
        except ProbeError as exc:
            log.warning("frame at %.2fs failed: %s", at_s, exc)
            return ""
        if out.is_file():
            return base64.b64encode(out.read_bytes()).decode("ascii")
        return ""


def detect_events(path: Path, ffmpeg_bin: str = FFMPEG) -> dict[str, list[tuple[float, float]]]:
    """Technical inspection across the whole timeline: black and frozen spans.

    Runs ffmpeg's own ``blackdetect`` and ``freezedetect`` filters once each
    over the file, which is cheap even for long videos, and returns the spans
    (start, end) each filter flagged.
    """
    events: dict[str, list[tuple[float, float]]] = {"black": [], "freeze": []}
    for name, filter_expr, pattern in (
        ("black", "blackdetect=d=0.3:pix_th=0.10", r"black_start: ([\d.]+) black_end: ([\d.]+)"),
        (
            "freeze",
            "freezedetect=n=0.003:d=1.5",
            r"freeze_start: ([\d.]+) freeze_duration: ([\d.]+)",
        ),
    ):
        try:
            result = _run(
                [
                    ffmpeg_bin,
                    "-hide_banner",
                    "-filter_complex",
                    filter_expr,
                    "-i",
                    str(path),
                    "-f",
                    "null",
                    "-",
                ],
                timeout=300,
            )
        except ProbeError as exc:
            log.warning("%s detection failed on %s: %s", name, path.name, exc)
            continue
        for match in re.finditer(pattern, result.stderr):
            start, span = float(match.group(1)), float(match.group(2))
            events[name].append((start, start + span))
    return events
