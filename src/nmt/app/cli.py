"""Command-line interface (`nmt`) for single, interactive REPL, stdin/stdout, and file translation."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import typer

from nmt.config.loader import load_config
from nmt.inference.translator import Translator
from nmt.models.factory import ModelFactory
from nmt.tracking.registry import ExperimentRegistry
from nmt.utils.logging import configure_logging

app = typer.Typer(
    name="nmt",
    help="English-Vietnamese Neural Machine Translation CLI.",
    add_completion=False,
)


def _resolve_translator(
    model_key: str,
    model_config_path: Path | None,
    app_config_path: Path | None,
    device: str | None,
) -> Translator:
    cfg_paths: list[Path] = []
    if model_config_path:
        cfg_paths.append(model_config_path)
    if app_config_path:
        cfg_paths.append(app_config_path)
    overrides = [f"device={device}"] if device else None
    config = load_config(config_paths=cfg_paths, overrides=overrides)
    configure_logging(config.log_level)

    registry = ExperimentRegistry(config.paths.registry_path)
    checkpoint_path: Path | None = None

    if model_key == "production":
        prod_current = config.paths.production_dir / "current"
        if prod_current.exists():
            checkpoint_path = prod_current
        else:
            rec = registry.get_run("production")
            if rec and rec.best_checkpoint_dir:
                checkpoint_path = Path(rec.best_checkpoint_dir)
    elif model_key != "baseline":
        candidate_path = Path(model_key)
        if candidate_path.exists():
            checkpoint_path = candidate_path
        else:
            rec = registry.get_run(model_key)
            if rec is None:
                raise typer.BadParameter(f"Unknown model key or checkpoint path: '{model_key}'")
            if rec.best_checkpoint_dir:
                checkpoint_path = Path(rec.best_checkpoint_dir)

    bundle = ModelFactory.load(
        model_config=config.model,
        checkpoint_path=checkpoint_path,
        device_preference=config.device,
        mode="infer",
        cache_dir=config.paths.pretrained_cache_dir,
    )
    return Translator(bundle=bundle, default_decoding=config.model.decoding)


@app.command()
def translate(
    text: Annotated[
        str | None,
        typer.Argument(help="English text to translate. Reads stdin if omitted."),
    ] = None,
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model alias (`baseline`, `production`, run_id, or path)."),
    ] = "baseline",
    model_config: Annotated[
        Path | None,
        typer.Option("--model-config"),
    ] = Path("configs/models/envit5_base.yaml"),
    app_config: Annotated[Path | None, typer.Option("--app-config")] = None,
    device: Annotated[
        str | None,
        typer.Option("--device", help="Device override (`auto`, `cuda`, `mps`, `cpu`)."),
    ] = None,
    beams: Annotated[int | None, typer.Option("--beams", min=1, max=16, help="Beam search width.")] = None,
    max_tokens: Annotated[int | None, typer.Option("--max-tokens", min=1, max=2048)] = None,
    input_file: Annotated[
        Path | None,
        typer.Option("--input-file", "-i", help="Input .txt or .csv file."),
    ] = None,
    output_file: Annotated[
        Path | None,
        typer.Option("--output-file", "-o", help="Output translated file."),
    ] = None,
    src_column: Annotated[str, typer.Option("--src-column", help="Source column for CSV input.")] = "src_en",
    interactive: Annotated[
        bool,
        typer.Option("--interactive", help="Start interactive translation REPL."),
    ] = False,
) -> None:
    """Translate English text, stdin streams, or files into Vietnamese."""
    translator = _resolve_translator(model, model_config, app_config, device)
    decoding_overrides = {
        k: v
        for k, v in {
            "num_beams": beams,
            "max_new_tokens": max_tokens,
        }.items()
        if v is not None
    }

    if input_file is not None:
        out_path = output_file or input_file.with_name(f"{input_file.stem}_vi{input_file.suffix}")
        written = translator.translate_file(
            input_path=input_file,
            output_path=out_path,
            src_column=src_column,
            decoding_overrides=decoding_overrides or None,
        )
        typer.echo(f"Translated file saved to: {written}")
        return

    if interactive:
        typer.echo("Interactive En->Vi NMT REPL (type 'exit' or Ctrl+D to quit):")
        while True:
            try:
                line = input("EN> ").strip()
            except EOFError:
                break
            if not line or line.lower() in {"exit", "quit"}:
                break
            res = translator.translate(line, decoding_overrides=decoding_overrides or None)
            typer.echo(f"VI> {res.translated_text}  ({res.latency_ms:.1f} ms)")
        return

    if text is None:
        if not sys.stdin.isatty():
            stdin_lines = sys.stdin.read().splitlines()
            results = translator.translate_batch(stdin_lines, decoding_overrides=decoding_overrides or None)
            for res in results:
                typer.echo(res.translated_text)
            return
        raise typer.BadParameter("Provide TEXT argument, --input-file, --interactive, or pipe via stdin.")

    result = translator.translate(text, decoding_overrides=decoding_overrides or None)
    typer.echo(result.translated_text)


@app.command("models")
def list_models(
    registry_path: Annotated[Path, typer.Option("--registry")] = Path("experiments/registry.json"),
) -> None:
    """List registered models and their evaluation scores from `experiments/registry.json`."""
    registry = ExperimentRegistry(registry_path)
    runs = registry.list_runs()
    if not runs:
        typer.echo("No registered runs found yet.")
        return

    for run in runs:
        test_bleu = run.test_metrics.get("test", {}).get("bleu", "N/A")
        prod_marker = " [PRODUCTION]" if run.promoted else ""
        typer.echo(
            f"{run.run_id}{prod_marker} | model={run.model_short_name} | mode={run.mode} "
            f"| status={run.status} | test_bleu={test_bleu}"
        )


if __name__ == "__main__":
    app()
