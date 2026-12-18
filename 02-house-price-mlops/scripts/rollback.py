"""
Rollback the @champion alias in MLflow Model Registry back to @previous
(or an explicit --target-version) while preserving version traceability.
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


def rollback_champion(
    target_version: Optional[str] = None,
    model_name: str = MLFLOW_CONFIG["registered_model_name"],
) -> None:
    mlflow.set_tracking_uri(MLFLOW_CONFIG["tracking_uri"])
    client = MlflowClient(tracking_uri=MLFLOW_CONFIG["tracking_uri"])

    champion_alias = MLFLOW_ALIASES["champion"]
    challenger_alias = MLFLOW_ALIASES["challenger"]
    previous_alias = MLFLOW_ALIASES["previous"]

    print_alias_state(client, model_name, "BEFORE ROLLBACK")

    current_champion = _get_alias_version(client, model_name, champion_alias)
    resolved_target = target_version or _get_alias_version(
        client, model_name, previous_alias
    )

    if resolved_target is None:
        print(
            f"[ERROR] No @{previous_alias} alias found and no --target-version specified. Cannot rollback."
        )
        sys.exit(1)

    if current_champion == resolved_target:
        print(f"\n[NO-OP] v{resolved_target} is already @{champion_alias}.")
        return

    try:
        client.get_model_version(name=model_name, version=resolved_target)
    except MlflowException as exc:
        print(f"[ERROR] Rollback target v{resolved_target} does not exist: {exc}")
        sys.exit(1)

    # Restore @champion to @previous (or explicit --target-version)
    client.set_registered_model_alias(
        name=model_name,
        alias=champion_alias,
        version=resolved_target,
    )

    # Re-point @challenger to the rolled-back champion so its version remains tracked
    if current_champion is not None:
        client.set_registered_model_alias(
            name=model_name,
            alias=challenger_alias,
            version=current_champion,
        )

    timestamp = datetime.now(timezone.utc).isoformat()
    client.set_model_version_tag(
        name=model_name,
        version=resolved_target,
        key="rolled_back_at_utc",
        value=timestamp,
    )
    if current_champion is not None:
        client.set_model_version_tag(
            name=model_name,
            version=resolved_target,
            key="rolled_back_from_version",
            value=current_champion,
        )

    print_alias_state(client, model_name, "AFTER ROLLBACK")
    print(
        f"\n[SUCCESS] Rolled back @{champion_alias} from "
        f"{f'v{current_champion}' if current_champion else 'None'} to v{resolved_target}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rollback @champion alias in MLflow Model Registry to @previous."
    )
    parser.add_argument(
        "--target-version",
        type=str,
        default=None,
        help="Optional explicit version to restore (defaults to @previous alias).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=MLFLOW_CONFIG["registered_model_name"],
        help="Registered model name in MLflow.",
    )
    args = parser.parse_args()
    rollback_champion(
        target_version=args.target_version,
        model_name=args.model_name,
    )


if __name__ == "__main__":
    main()