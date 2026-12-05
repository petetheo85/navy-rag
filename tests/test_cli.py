"""Unit tests for the unified navy-rag command-line interface."""
from __future__ import annotations

import pytest

from navy_rag.cli.main import build_parser


def test_cli_parser_builds():
    parser = build_parser()
    assert parser.prog == "navy-rag"


def test_cli_help_exits_cleanly():
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--help"])
    assert exc_info.value.code == 0

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["ingest", "--help"])
    assert exc_info.value.code == 0

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["download", "--help"])
    assert exc_info.value.code == 0


def test_cli_download_invokes_handler():
    from unittest.mock import patch

    from navy_rag.cli.main import main

    with patch("navy_rag.cli.download.sync_corpus", return_value=[]) as mock_sync:
        code = main(["download", "--force"])
        assert code == 0
        mock_sync.assert_called_once()


def test_cli_download_all_invokes_crawlers():
    from unittest.mock import patch

    from navy_rag.cli.main import main

    with (
        patch("navy_rag.cli.download.sync_corpus", return_value=[]),
        patch("navy_rag.ingestion.crawlers.milpersman.crawl_milpersman") as mock_milpersman,
        patch("navy_rag.ingestion.crawlers.uniform_regs.crawl_uniform_regs") as mock_uniforms,
    ):
        code = main(["download", "--all"])
        assert code == 0
        mock_milpersman.assert_called_once()
        mock_uniforms.assert_called_once()


def test_resolve_default_base_dir_cwd_fallback(tmp_path, monkeypatch):
    import navy_rag.config as config_mod

    # Setup manifest in tmp_path mimicking repo root
    manifest = tmp_path / "data" / "manifests" / "corpus_manifest.yaml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("manifest: test")

    monkeypatch.chdir(tmp_path)

    # Simulate running from site-packages where parents[2] has no manifest
    fake_config_file = tmp_path / "site-packages" / "navy_rag" / "config.py"
    fake_config_file.parent.mkdir(parents=True)
    fake_config_file.touch()

    monkeypatch.setattr(config_mod, "__file__", str(fake_config_file))
    resolved = config_mod._resolve_default_base_dir()
    assert resolved == tmp_path


def test_validate_settings_rejects_missing_key() -> None:
    from navy_rag.config import Settings, validate_settings

    bad_settings = Settings(llm_provider="google_genai", google_api_key=None)
    with pytest.raises(ValueError, match="Missing required environment variable 'GOOGLE_API_KEY'"):
        validate_settings(bad_settings)


def test_validate_settings_rejects_placeholder_key() -> None:
    from navy_rag.config import Settings, validate_settings

    bad_settings = Settings(
        llm_provider="google_genai",
        google_api_key="your_google_api_key_here",
    )
    with pytest.raises(ValueError, match="Invalid or placeholder secret"):
        validate_settings(bad_settings)


def test_validate_settings_accepts_valid_key() -> None:
    from navy_rag.config import Settings, validate_settings

    valid_settings = Settings(
        llm_provider="google_genai",
        google_api_key="AIzaSyA1234567890abcdefghijklmnopqrst",
    )
    validate_settings(valid_settings)


def test_ci_workflow_runs_credential_free_on_push_and_pr() -> None:
    from pathlib import Path

    import yaml

    ci_path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"
    raw_text = ci_path.read_text(encoding="utf-8")
    assert "secrets." not in raw_text

    workflow = yaml.safe_load(raw_text)
    triggers = workflow.get("on") or workflow.get(True)
    assert "push" in triggers
    assert "pull_request" in triggers

    steps = workflow["jobs"]["lint-and-test"]["steps"]
    commands = "\n".join(step.get("run", "") for step in steps)
    assert "ruff check" in commands
    assert "pytest tests/" in commands



