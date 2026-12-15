"""Dataset loading and schema validation."""

import json
from pathlib import Path

from pydantic import ValidationError

from alfred_pro.datasets.schema import GoldenTestCase


class DatasetLoadError(Exception):
    """Raised when a dataset cannot be loaded or validated."""


def load_dataset(file_path: str | Path) -> list[GoldenTestCase]:
    """Load and validate JSON or JSONL golden datasets."""

    path = Path(file_path)

    if not path.is_file():
        raise DatasetLoadError(
            f"Dataset file not found: {path}"
        )

    if path.suffix.lower() not in {".json", ".jsonl"}:
        raise DatasetLoadError(
            f"Unsupported dataset format: {path.suffix}"
        )

    try:
        with path.open(encoding="utf-8") as file:
            if path.suffix.lower() == ".json":
                content = json.load(file)

                records = (
                    content if isinstance(content, list)
                    else [content]
                )
            else:
                records = [
                    json.loads(line)
                    for line in file
                    if line.strip()
                ]

    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetLoadError(
            f"Unable to read dataset {path}: {exc}"
        ) from exc

    if not records:
        raise DatasetLoadError("Dataset contains no records")

    validated_cases = []

    for index, record in enumerate(records, start=1):
        try:
            case = GoldenTestCase.model_validate(record)
            validated_cases.append(case)

        except ValidationError as exc:
            raise DatasetLoadError(
                f"Invalid record {index} in {path}: {exc}"
            ) from exc

    return validated_cases
