"""Suite config (arbiter.yaml) and scenario loading."""

from __future__ import annotations

import glob
import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError

from arbiter.llm import LLMConfig
from arbiter.models import Scenario


class ConfigError(Exception):
    pass


class TargetConfig(BaseModel):
    type: str  # vesper | openai_chat | python
    options: dict[str, Any] = Field(default_factory=dict)


class SuiteConfig(BaseModel):
    name: str = "agent-evals"
    target: TargetConfig
    scenarios: list[str] = Field(default_factory=lambda: ["scenarios/**/*.yaml"])
    judge: LLMConfig | None = None
    simulator: LLMConfig | None = None  # defaults to the judge's settings
    repeat: int = Field(default=1, ge=1, le=50)
    concurrency: int = Field(default=2, ge=1, le=32)
    min_pass_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    turn_timeout_s: float = 60.0
    redteam: dict[str, Any] | None = None  # {domain: "...", forbidden_tools: [...]}
    root: Path = Path(".")

    @property
    def simulator_config(self) -> LLMConfig | None:
        return self.simulator or self.judge


_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env(value: Any) -> Any:
    """Expand ${VAR} and ${VAR:-default} in config values."""
    if isinstance(value, str):
        return _ENV.sub(lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""), value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def load_suite(path: str | Path) -> SuiteConfig:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"{path} not found. Run `arbiter init` to create one.")
    try:
        raw = _expand_env(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
        target = raw.get("target") or {}
        if isinstance(target, dict) and "type" in target:
            raw["target"] = {"type": target["type"],
                             "options": {k: v for k, v in target.items() if k != "type"}}
        return SuiteConfig(**raw, root=path.parent.resolve())
    except (yaml.YAMLError, ValidationError, TypeError) as exc:
        raise ConfigError(f"invalid {path}: {exc}") from exc


def load_scenarios(config: SuiteConfig, only: list[str] | None = None,
                   tags: list[str] | None = None) -> list[Scenario]:
    files: list[Path] = []
    for pattern in config.scenarios:
        matches = sorted(glob.glob(str(config.root / pattern), recursive=True))
        files.extend(Path(m) for m in matches)
    scenarios: list[Scenario] = []
    seen: dict[str, str] = {}
    for file in dict.fromkeys(files):
        try:
            docs = list(yaml.safe_load_all(file.read_text(encoding="utf-8")))
        except yaml.YAMLError as exc:
            raise ConfigError(f"{file}: invalid YAML: {exc}") from exc
        for doc in docs:
            if not doc:
                continue
            items = doc if isinstance(doc, list) else [doc]
            for item in items:
                try:
                    sc = Scenario(**item, source=str(file.relative_to(config.root)))
                except (ValidationError, TypeError) as exc:
                    raise ConfigError(f"{file}: {exc}") from exc
                if sc.id in seen:
                    raise ConfigError(f"duplicate scenario id {sc.id!r} in {file} and {seen[sc.id]}")
                seen[sc.id] = str(file)
                scenarios.append(sc)
    if only:
        scenarios = [s for s in scenarios if s.id in only]
    if tags:
        scenarios = [s for s in scenarios if set(tags) & set(s.tags)]
    return scenarios
