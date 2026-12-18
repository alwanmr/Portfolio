"""
Promote a quality-gate-validated MLflow Model Registry version to @champion,
demoting the previous @champion to @previous atomically.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from src.config import MLFLOW_ALIASES, MLFLOW_CONFIG


def _get_alias_version(
    client: MlflowClient,
    model_name: str,
    alias: str,
) -> Optional[str]:
    try:
        mv = client.get_model_version_by_alias(name=model_name, alias=alias)
        return str(mv.version)
    except MlflowException:
        return None


def print_alias_state(client: MlflowClient, model_name: str, header: str) -> None:
    champion_alias = MLFLOW_ALIASES["champion"]
    challenger_alias = MLFLOW_ALIASES["challenger"]
    previous_alias = MLFLOW_ALIASES["previous"]

    print(f"\n=== {header} ({model_name}) ===")
    for alias in (champion_alias, challenger_alias, previous_alias):
        ver = _get_alias_version(client, model_name, alias)
        print(f"  @{alias:<10} -> {f'v{ver}' if ver else 'None'}")


def promote_model_version(
    target_version: str,
    model_name: str = MLFLOW_CONFIG["registered_model_name"],
    force: bool = False,
) -> None:
    mlflow.set_tracking_uri(MLFLOW_CONFIG["tracking_uri"])
    client = MlflowClient(tracking_uri=MLFLOW_CONFIG["tracking_uri"])

    champion_alias = MLFLOW_ALIASES["champion"]
    challenger_alias = MLFLOW_ALIASES["challenger"]
    previous_alias = MLFLOW_ALIASES["previous"]

    # 1. Verify target version exists and passed quality gates
    try:
        target_mv = client.get_model_version(name=model_name, version=target_version)
    except MlflowException as exc:
        print(f"[ERROR] Model version v{target_version} not found for '{model_name}': {exc}")
        sys.exit(1)

    qg_status = target_mv.tags.get("quality_gate_status", "UNKNOWN")
    if qg_status != "PASSED" and not force:
        print(
            f"[BLOCKED] Refusing to promote v{target_version}: "
            f"quality_gate_status='{qg_status}' (expected 'PASSED'). Use --force to override."
        )
        sys.exit(1)

    print_alias_state(client, model_name, "BEFORE PROMOTION")

    current_champion = _get_alias_version(client, model_name, champion_alias)
    current_challenger = _get_alias_version(client, model_name, challenger_alias)

    if current_champion == target_version:
        print(f"\n[NO-OP] v{target_version} is already @{champion_alias}.")
        return

    # 2. Demote existing @champion to @previous
    if current_champion is not None:
        client.set_registered_model_alias(
            name=model_name,
            alias=previous_alias,
            version=current_champion,
        )

    # 3. Clear @challenger if target_version held that alias
    if current_challenger == target_version:
        client.delete_registered_model_alias(
            name=model_name,
            alias=challenger_alias,
        )

    # 4. Promote target_version to @champion
    client.set_registered_model_alias(
        name=model_name,
        alias=champion_alias,
        version=target_version,
    )

    timestamp = datetime.now(timezone.utc).isoformat()
    client.set_model_version_tag(
        name=model_name,
        version=target_version,
        key="promoted_at_utc",
        value=timestamp,
    )
    if current_champion is not None:
        client.set_model_version_tag(
            name=model_name,
            version=target_version,
            key="promoted_from_version",
            value=current_champion,
        )

    print_alias_state(client, model_name, "AFTER PROMOTION")
    print(f"\n[SUCCESS] Promoted {model_name} v{target_version} to @{champion_alias}.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Promote a validated MLflow Model Registry version to @champion."
    )
    parser.add_argument(
        "--version",
        type=str,
        required=True,
        help="Model version number to promote to @champion (e.g., 2).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=MLFLOW_CONFIG["registered_model_name"],
        help="Registered model name in MLflow.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass quality_gate_status tag check.",
    )
    args = parser.parse_args()
    promote_model_version(
        target_version=args.version,
        model_name=args.model_name,
        force=args.force,
    )


if __name__ == "__main__":
    main()