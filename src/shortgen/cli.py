"""The ``shortgen`` command line. A thin layer over :mod:`shortgen.app`."""

from __future__ import annotations

import functools
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, ParamSpec, TypeVar

import typer
from rich.console import Console

from shortgen import __version__, app
from shortgen.config import load_config, process_environment
from shortgen.console import RichReporter, print_doctor, print_status, print_summary
from shortgen.doctor import has_failures
from shortgen.domain.models import AspectRatio
from shortgen.errors import ShortgenError, StageFailedError
from shortgen.logging import configure_logging
from shortgen.pipeline.catalog import GENERATE_STAGES, RENDER_STAGES
from shortgen.pipeline.stage import StageName
from shortgen.studio.contracts import RunStatus

P = ParamSpec("P")
R = TypeVar("R")

EXIT_FAILURE = 1
EXIT_INTERRUPTED = 130

cli = typer.Typer(
    name="shortgen",
    help="Turn a short story or script into a narrated, captioned vertical video. Locally.",
    no_args_is_help=True,
    add_completion=False,
)
studio_cli = typer.Typer(
    name="studio",
    help=(
        "The autonomous studio: give a topic, get an evaluated, revised video. "
        "Agents research, write, storyboard, produce, evaluate and revise."
    ),
    no_args_is_help=True,
)
cli.add_typer(studio_cli)

out = Console()  # results: stdout
err = Console(stderr=True)  # logs, progress and errors: stderr

ProjectArg = Annotated[Path, typer.Argument(help="Project directory.", show_default=False)]
ForceOpt = Annotated[bool, typer.Option("--force", help="Redo work even if it is up to date.")]
ConfigOpt = Annotated[
    Path | None, typer.Option("--config", "-c", help="Extra YAML config merged over the defaults.")
]


@dataclass(frozen=True)
class State:
    """Options shared by every command, carried on the Typer context."""

    config_file: Path | None


def handle_errors(command: Callable[P, R]) -> Callable[P, R]:
    """Turn expected failures into one-line messages and the right exit code."""

    @functools.wraps(command)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return command(*args, **kwargs)
        except KeyboardInterrupt:
            err.print(
                "\n[yellow]Interrupted.[/yellow] Progress is saved; run the same command to resume."
            )
            raise typer.Exit(EXIT_INTERRUPTED) from None
        except StageFailedError as failure:
            err.print(f"[red]error:[/red] {failure}", soft_wrap=True)
            err.print(
                "Other scenes were still processed. Fix the cause and re-run to retry only these."
            )
            raise typer.Exit(EXIT_FAILURE) from None
        except ShortgenError as failure:
            err.print(f"[red]error:[/red] {failure}", soft_wrap=True)
            raise typer.Exit(EXIT_FAILURE) from None

    return wrapper


def _version(value: bool) -> None:
    if value:
        out.print(f"shortgen {__version__}")
        raise typer.Exit


@cli.callback()
def main(
    ctx: typer.Context,
    config: ConfigOpt = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show debug logs.")] = False,
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version.")
    ] = False,
) -> None:
    """Global options, applied before any command runs."""
    ctx.obj = State(config_file=config)
    env = process_environment()
    try:
        settings = load_config(config_file=config, env=env).runtime
    except ShortgenError as failure:
        err.print(f"[red]error:[/red] {failure}", soft_wrap=True)
        raise typer.Exit(EXIT_FAILURE) from None
    configure_logging("DEBUG" if verbose else settings.log_level, settings.log_format, err)


def _config_file(ctx: typer.Context) -> Path | None:
    shared = ctx.obj
    return shared.config_file if isinstance(shared, State) else None


def _execute(
    ctx: typer.Context,
    project: Path,
    stages: tuple[StageName, ...] | None,
    force: bool,
    scenes: list[str] | None = None,
) -> None:
    summary = app.execute(
        project,
        stages,
        force=force,
        scene_ids=scenes or None,
        config_file=_config_file(ctx),
        env=process_environment(),
        reporter=RichReporter(err),
    )
    print_summary(out, summary)


@cli.command()
@handle_errors
def init(
    project: ProjectArg,
    script: Annotated[
        Path | None, typer.Option("--script", "-s", help="Script file (.md or .txt).")
    ] = None,
    topic: Annotated[
        str | None, typer.Option("--topic", "-t", help="Topic for an LLM planner to write about.")
    ] = None,
    name: Annotated[
        str | None, typer.Option(help="Project name (default: directory name).")
    ] = None,
    aspect: Annotated[
        AspectRatio | None, typer.Option(help="Frame shape for this project.")
    ] = None,
) -> None:
    """Create a project directory from a script file or a topic."""
    manifest = app.init_project(project, script_file=script, topic=topic, name=name, aspect=aspect)
    out.print(
        f"Created project [bold]{manifest.project.name}[/bold] at {project.resolve()}",
        soft_wrap=True,
    )


@cli.command()
@handle_errors
def plan(ctx: typer.Context, project: ProjectArg, force: ForceOpt = False) -> None:
    """Split the script into scenes with a shot list."""
    _execute(ctx, project, (StageName.PLAN,), force)


@cli.command()
@handle_errors
def generate(
    ctx: typer.Context,
    project: ProjectArg,
    stage: Annotated[
        list[StageName] | None,
        typer.Option(
            "--stage",
            help="Stage to run; repeat for several. Default: speech, align, image, video.",
        ),
    ] = None,
    scene: Annotated[
        list[str] | None,
        typer.Option("--scene", help="Limit to a scene id such as s003; repeatable."),
    ] = None,
    force: ForceOpt = False,
) -> None:
    """Generate narration, alignment, illustrations and clips."""
    _execute(ctx, project, tuple(stage) if stage else GENERATE_STAGES, force, scene)


@cli.command()
@handle_errors
def render(ctx: typer.Context, project: ProjectArg, force: ForceOpt = False) -> None:
    """Build subtitles, compose scene segments and render the final MP4."""
    _execute(ctx, project, RENDER_STAGES, force)


@cli.command()
@handle_errors
def run(
    ctx: typer.Context,
    source: Annotated[
        Path | None,
        typer.Argument(
            help="A script file (.md/.txt) or an existing project directory.", show_default=False
        ),
    ] = None,
    project: Annotated[
        Path | None,
        typer.Option("--project", "-p", help="Project directory (default: projects/<name>)."),
    ] = None,
    topic: Annotated[
        str | None,
        typer.Option("--topic", "-t", help="Write the script from a topic (needs an LLM planner)."),
    ] = None,
    aspect: Annotated[
        AspectRatio | None, typer.Option(help="Frame shape, for a new project.")
    ] = None,
    force: ForceOpt = False,
) -> None:
    """Run the whole pipeline: script in, video out. Safe to re-run; it resumes."""
    target = app.prepare_project(source, project_dir=project, topic=topic, aspect=aspect)
    _execute(ctx, target, None, force)


@cli.command()
@handle_errors
def status(
    ctx: typer.Context,
    project: ProjectArg,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Show what is done, out of date, failed or blocked. Runs nothing."""
    context = app.build_context(project, config_file=_config_file(ctx), env=process_environment())
    report = app.project_status(context)
    if as_json:
        typer.echo(report.model_dump_json(indent=2))
    else:
        print_status(out, report)


@cli.command()
@handle_errors
def doctor(
    ctx: typer.Context,
    project: Annotated[
        Path | None, typer.Option("--project", "-p", help="Also apply this project's config.yaml.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Check ffmpeg, the compute device, memory and the configured models."""
    checks = app.doctor(
        project_dir=project, config_file=_config_file(ctx), env=process_environment()
    )
    if as_json:
        typer.echo(json.dumps([check.model_dump(mode="json") for check in checks], indent=2))
    else:
        print_doctor(out, checks)
    if has_failures(checks):
        raise typer.Exit(EXIT_FAILURE)


# --- the autonomous studio -----------------------------------------------------


@studio_cli.command("run")
@handle_errors
def studio_run(
    ctx: typer.Context,
    project: Annotated[
        Path | None,
        typer.Argument(
            help="Project directory. Omit to create projects/<topic>.", show_default=False
        ),
    ] = None,
    topic: Annotated[
        str | None, typer.Option("--topic", "-t", help="What the video is about.")
    ] = None,
    script: Annotated[
        Path | None, typer.Option("--script", "-s", help="Use this script instead of researching.")
    ] = None,
    style: Annotated[
        str | None, typer.Option("--style", help="Style DNA profile name from styles/.")
    ] = None,
    max_rounds: Annotated[
        int | None, typer.Option("--max-rounds", help="Evaluation rounds before escalating.")
    ] = None,
) -> None:
    """Topic in, evaluated and revised video out. Safe to re-run: it resumes."""
    from shortgen.studio import service

    if project is None:
        if topic is None:
            raise ShortgenError("give a project directory, or --topic to create one")
        project = Path("projects") / app.slugify(topic)[:60]
    state = service.run_studio(
        project,
        topic=topic,
        script_file=script,
        config_file=_config_file(ctx),
        style=style,
        max_rounds=max_rounds,
        env=process_environment(),
    )
    out.print(
        f"[bold]{state.status.value.replace('_', ' ')}[/bold] after {state.round} evaluation "
        f"round(s): {project.resolve()}",
        soft_wrap=True,
    )
    if state.status is RunStatus.NEEDS_HUMAN:
        err.print(f"See {service.escalation_path(project)} for what to do next.")


@studio_cli.command("status")
@handle_errors
def studio_status(
    ctx: typer.Context,
    project: ProjectArg,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Show the studio's phases, verdict, findings and budget. Runs nothing."""
    from shortgen.studio import service

    snapshot = service.studio_status(project)
    if as_json:
        typer.echo(json.dumps(snapshot, indent=2))
        return
    title = snapshot["status"].replace("_", " ").title()
    out.print(f"[bold]{title}[/bold] — round {snapshot['round']}")
    for name, record in snapshot["phases"].items():
        marks = {"done": "[green]✓[/green]", "failed": "[red]✗[/red]", "running": "[cyan]…[/cyan]"}
        mark = marks.get(record["status"], "·")
        error = f" — {record['error']}" if record["error"] else ""
        out.print(f"  {mark} {name}: {record['status']}{error}", soft_wrap=True)
    if snapshot["latest_verdict"]:
        out.print(f"  verdict: {snapshot['latest_verdict']} (score {snapshot['latest_score']:.0f})")
    for finding in snapshot["findings"]:
        out.print(
            f"  [red]{finding['severity']}[/red] {finding['scene_id'] or '—'} "
            f"{finding['dimension']}: {finding['reason']}",
            soft_wrap=True,
        )
    budget = snapshot["budget"]
    out.print(
        f"  budget: {budget['llm_calls']} LLM calls, "
        f"{budget['input_tokens']}+{budget['output_tokens']} tokens"
    )
    if snapshot["escalation_reason"]:
        err.print(f"  needs a human: {snapshot['escalation_reason']}", soft_wrap=True)


@studio_cli.command("approve")
@handle_errors
def studio_approve(
    project: ProjectArg,
    note: Annotated[
        str, typer.Option("--note", help="Why you approved it, recorded in the log.")
    ] = "",
) -> None:
    """Explicitly approve a project the evaluator escalated to you."""
    from shortgen.studio import service

    approved = service.approve_studio(project, note)
    out.print(f"[bold]Approved[/bold] by you: {approved.project_dir}")


@studio_cli.command("evaluate")
@handle_errors
def studio_evaluate(ctx: typer.Context, project: ProjectArg) -> None:
    """Re-run the evaluator only, e.g. after fixing something by hand."""
    from shortgen.studio import service

    report = service.load_latest_evaluation(project)
    out.print(f"Round {report.round}: {report.verdict.value}, score {report.overall_score:.0f}")
    for finding in report.findings:
        out.print(
            f"  [red]{finding.severity.value}[/red] {finding.scene_id or '—'} "
            f"{finding.dimension}: {finding.reason} → {finding.fix_instruction}",
            soft_wrap=True,
        )


@studio_cli.command("style")
@handle_errors
def studio_style_list() -> None:
    """List the stored Style DNA profiles."""
    from shortgen.config import process_environment
    from shortgen.studio.style_dna import StyleStore

    env = process_environment()
    styles_dir = Path(_styles_dir(env))
    store = StyleStore(styles_dir)
    names = store.list_styles()
    if not names:
        out.print("No styles yet. Create one: shortgen studio style create --name my-style")
        return
    for name in names:
        profile = store.load(name)
        look = profile.visual.style or "(no visual style yet)"
        out.print(f"  [bold]{name}[/bold] v{profile.version} — {look}")


@studio_cli.command("style-create")
@handle_errors
def studio_style_create(
    name: Annotated[str, typer.Argument(help="A short name for the profile.")],
) -> None:
    """Create an empty Style DNA profile to fill with your rules and references."""
    from shortgen.studio.style_dna import StyleStore

    styles_dir = _styles_dir(process_environment())
    profile = StyleStore(styles_dir).create(name)
    out.print(f"Created style [bold]{profile.name}[/bold] at {styles_dir / name}")


@studio_cli.command("style-import")
@handle_errors
def studio_style_import(
    name: Annotated[str, typer.Argument(help="The profile to extend.")],
    instructions: Annotated[
        Path, typer.Argument(help="A .md/.txt file with your production instructions, verbatim.")
    ],
) -> None:
    """Append written production instructions to a profile, stored exactly as given."""
    from shortgen.studio.style_dna import StyleStore

    text = instructions.read_text(encoding="utf-8")
    profile = StyleStore(_styles_dir(process_environment())).import_instructions(name, text)
    blocks = len(profile.raw_instructions)
    out.print(
        f"Imported {blocks} instruction block(s) into [bold]{name}[/bold] (v{profile.version})"
    )


@studio_cli.command("style-analyze")
@handle_errors
def studio_style_analyze(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="The profile to extend.")],
    refs: Annotated[
        list[Path], typer.Option("--ref", help="A reference video/image/audio file; repeatable.")
    ],
) -> None:
    """Analyse reference videos, images and audio into structured style sections."""
    from shortgen.studio.llm import select_client
    from shortgen.studio.style_dna import StyleStore

    env = process_environment()
    config = load_config(config_file=_config_file(ctx), env=env)
    llm = select_client(
        env,
        {
            "backend": config.studio.llm.backend,
            "model": config.studio.llm.model,
            "base_url": config.studio.llm.base_url,
        },
    )
    profile = StyleStore(_styles_dir(env)).analyze_references(name, refs, llm)
    out.print(f"Analysed {len(refs)} reference(s) into [bold]{name}[/bold] (v{profile.version})")


@studio_cli.command("style-show")
@handle_errors
def studio_style_show(name: Annotated[str, typer.Argument(help="The profile to print.")]) -> None:
    """Print a Style DNA profile in full."""
    from shortgen.studio.style_dna import StyleStore

    profile = StyleStore(_styles_dir(process_environment())).load(name)
    typer.echo(profile.model_dump_json(indent=2))


def _styles_dir(env: dict[str, str]) -> Path:
    """The styles directory from config, resolved against the working directory."""
    config = load_config(env=env)
    return Path(config.studio.styles_dir).expanduser()
