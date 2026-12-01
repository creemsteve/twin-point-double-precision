"""Helpers for keeping benchmark reports alongside local checkpoints."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path


def save_benchmark_result(output_dir: Path, name: str, result: dict) -> Path:
    """Save one timestamped JSON report in the configured checkpoints folder."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    output = output_dir / f"{name}-{stamp}.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output
