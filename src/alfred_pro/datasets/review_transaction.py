"""Recoverable persistence of validated human review decisions."""

import base64
import hashlib
import json
import os
import tempfile
import uuid

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from alfred_pro.datasets.schema import GoldenTestCase
from alfred_pro.datasets.leakage import LeakageReport

from alfred_pro.datasets.review_store import (
    load_review_package,
    load_leakage_adjudications,
)

from alfred_pro.datasets.review_csv_import import (
    import_dataset_review_csv,
    import_leakage_review_csv,
)


TRANSACTION_VERSION = "1.0.0"


class ReviewTransactionError(RuntimeError):
    """Raised when review persistence cannot safely proceed."""


@dataclass
class ReviewTransactionResult:

    status: str
    transaction_id: str | None

    dataset_decisions_changed: int
    leakage_decisions_changed: int
    comments_changed: int

    release_authorized: bool = False
    registry_modified: bool = False

    def to_dict(self):

        return asdict(self)


def sha256_bytes(content: bytes) -> str:

    return hashlib.sha256(content).hexdigest()


def json_bytes(payload: dict) -> bytes:

    return (
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
    ).encode("utf-8")


def read_optional(path: Path) -> bytes | None:

    return path.read_bytes() if path.exists() else None


def encode_content(content: bytes | None) -> str | None:

    if content is None:
        return None

    return base64.b64encode(content).decode("ascii")


def decode_content(content: str | None) -> bytes | None:

    if content is None:
        return None

    return base64.b64decode(content, validate=True)


def atomic_write_bytes(path: Path, content: bytes) -> None:
    """Replace a file with complete, synchronized bytes."""

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=".review_transaction_",
            suffix=".tmp",
            delete=False,
        ) as file:

            temporary = Path(file.name)

            file.write(content)
            file.flush()

            os.fsync(file.fileno())

        os.replace(temporary, path)

    finally:

        if temporary is not None:
            temporary.unlink(missing_ok=True)


def transaction_root(root: Path) -> Path:

    return root / ".review_transactions"


def require_no_pending_transaction(root: str | Path) -> None:
    """Block review consumption during unfinished imports."""

    state = transaction_root(Path(root).resolve())

    if (
        (state / "pending.json").exists()
        or (state / "import.lock").exists()
    ):

        raise ReviewTransactionError(
            "Unfinished or active review transaction. "
            "Complete recovery before continuing."
        )


@contextmanager
def exclusive_import_lock(root: Path):
    """Cooperative lock for review import operations."""

    state = transaction_root(root)

    state.mkdir(parents=True, exist_ok=True)

    lock = state / "import.lock"

    try:

        descriptor = os.open(
            lock,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
        )

    except FileExistsError as exc:

        raise ReviewTransactionError(
            "Another review import is active "
            "or a stale lock requires investigation."
        ) from exc

    try:

        with os.fdopen(descriptor, "wb") as file:

            file.write(json_bytes({
                "pid": os.getpid(),
            }))

            file.flush()

            os.fsync(file.fileno())

        yield

    finally:

        lock.unlink(missing_ok=True)


def validate_artifact_paths(
    root: Path,
    package_path: Path,
    adjudication_path: Path,
    comments_path: Path,
) -> None:

    paths = [
        package_path,
        adjudication_path,
        comments_path,
    ]

    if len(set(paths)) != 3:

        raise ReviewTransactionError(
            "Review artifact paths must be distinct"
        )

    suffixes = (
        "_review_package.json",
        "_adjudications.json",
        "_comments.json",
    )

    batches = []

    for path, suffix in zip(paths, suffixes):

        if (
            path.parent != root
            or not path.name.endswith(suffix)
        ):

            raise ReviewTransactionError(
                "Invalid review artifact path"
            )

        batches.append(
            path.name.removesuffix(suffix)
        )

    if (
        len(set(batches)) != 1
        or not batches[0].startswith("batch_")
    ):

        raise ReviewTransactionError(
            "Review artifact batch mismatch"
        )


def build_comments_artifact(
    package,
    comments: dict[str, str],
) -> dict:
    """Bind human feedback to immutable case content."""

    fingerprints = {
        item.test_case_id: item.content_sha256
        for item in package.cases
    }

    if set(comments) - set(fingerprints):

        raise ReviewTransactionError(
            "Comments contain unknown case IDs"
        )

    return {
        "schema_version": TRANSACTION_VERSION,
        "batch_name": package.batch_name,
        "package_sha256": package.package_sha256,
        "reviewer": package.reviews.reviewer,
        "comments": {
            case_id: {
                "content_sha256": fingerprints[case_id],
                "comment": comment,
            }
            for case_id, comment in sorted(
                comments.items()
            )
        },
    }


def load_existing_comments(
    path: Path,
    package,
) -> dict[str, str]:

    if not path.exists():
        return {}

    try:

        payload = json.loads(
            path.read_text(encoding="utf-8")
        )

        comments = {
            case_id: item["comment"]
            for case_id, item in (
                payload["comments"].items()
            )
        }

        if not all(
            isinstance(value, str)
            for value in comments.values()
        ):

            raise ReviewTransactionError(
                "Invalid reviewer comment type"
            )

        expected = build_comments_artifact(
            package,
            comments,
        )

        if payload != expected:

            raise ReviewTransactionError(
                "Stale or invalid comments artifact"
            )

        return comments

    except (ValueError, KeyError, TypeError) as exc:

        raise ReviewTransactionError(
            "Invalid comments artifact"
        ) from exc


def make_transaction(
    before: dict[Path, bytes | None],
    after: dict[Path, bytes],
) -> dict:
    """Create a journal containing original and intended bytes."""

    if set(before) != set(after):

        raise ReviewTransactionError(
            "Transaction file sets differ"
        )

    transaction = {
        "schema_version": TRANSACTION_VERSION,
        "transaction_id": uuid.uuid4().hex,
        "files": [],
    }

    for path in sorted(after):

        original = before[path]
        intended = after[path]

        transaction["files"].append({
            "filename": path.name,
            "before": encode_content(original),
            "after": encode_content(intended),
            "before_sha256": (
                sha256_bytes(original)
                if original is not None
                else None
            ),
            "after_sha256": sha256_bytes(intended),
        })

    transaction["journal_sha256"] = sha256_bytes(
        json_bytes(transaction)
    )

    return transaction


def validate_transaction(root: Path, journal: dict):
    """Validate journal integrity and destination scope."""

    import re

    payload = dict(journal)

    recorded_hash = payload.pop(
        "journal_sha256", None
    )

    if recorded_hash != sha256_bytes(
        json_bytes(payload)
    ):

        raise ReviewTransactionError(
            "Transaction journal checksum mismatch"
        )

    if (
        payload.get("schema_version")
        != TRANSACTION_VERSION
    ):

        raise ReviewTransactionError(
            "Unsupported transaction version"
        )

    transaction_id = payload.get(
        "transaction_id", ""
    )

    if not re.fullmatch(
        r"[0-9a-f]{32}", transaction_id
    ):

        raise ReviewTransactionError(
            "Invalid transaction ID"
        )

    files = payload.get("files")

    if not isinstance(files, list) or len(files) != 3:

        raise ReviewTransactionError(
            "Invalid transaction file collection"
        )

    decoded = {}

    for item in files:

        filename = item["filename"]

        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or ":" in filename
            or Path(filename).name != filename
        ):

            raise ReviewTransactionError(
                "Unsafe transaction filename"
            )

        path = (root / filename).resolve()

        if path.parent != root or path in decoded:

            raise ReviewTransactionError(
                "Invalid transaction destination"
            )

        before = decode_content(item["before"])
        after = decode_content(item["after"])

        before_hash = (
            sha256_bytes(before)
            if before is not None
            else None
        )

        if (
            before_hash != item["before_sha256"]
            or after is None
            or sha256_bytes(after)
            != item["after_sha256"]
        ):

            raise ReviewTransactionError(
                "Transaction content checksum mismatch"
            )

        decoded[path] = (before, after)

    def find_path(suffix):

        matches = [
            path for path in decoded
            if path.name.endswith(suffix)
        ]

        if len(matches) != 1:

            raise ReviewTransactionError(
                "Invalid transaction artifact collection"
            )

        return matches[0]

    validate_artifact_paths(
        root,
        find_path("_review_package.json"),
        find_path("_adjudications.json"),
        find_path("_comments.json"),
    )

    return decoded


def complete_transaction(
    root: Path,
    journal: dict,
) -> str:
    """Complete or resume a journaled transaction."""

    decoded = validate_transaction(
        root,
        journal,
    )

    state = transaction_root(root)

    pending = state / "pending.json"

    history = (
        state / "history"
        / f"{journal['transaction_id']}.json"
    )

    journal_content = json_bytes(journal)

    if history.exists():

        if history.read_bytes() != journal_content:

            raise ReviewTransactionError(
                "Transaction history conflict"
            )

    # Preflight all destinations before writing any.
    for path, (before, after) in decoded.items():

        current = read_optional(path)

        if current not in (before, after):

            raise ReviewTransactionError(
                f"Transaction source changed: {path.name}"
            )

    for path, (before, after) in decoded.items():

        current = read_optional(path)

        if current == after:
            continue

        if current != before:

            raise ReviewTransactionError(
                f"Concurrent artifact modification: "
                f"{path.name}"
            )

        atomic_write_bytes(path, after)

    # Verify the complete intended state.
    for path, (_, after) in decoded.items():

        if read_optional(path) != after:

            raise ReviewTransactionError(
                f"Transaction verification failed: "
                f"{path.name}"
            )

    if not history.exists():

        atomic_write_bytes(
            history,
            journal_content,
        )

    pending.unlink(missing_ok=True)

    return journal["transaction_id"]


def recover_review_transaction(
    root: str | Path,
) -> str | None:
    """Resume an interrupted transaction."""

    root = Path(root).resolve()

    with exclusive_import_lock(root):

        pending = (
            transaction_root(root)
            / "pending.json"
        )

        if not pending.exists():
            return None

        journal = json.loads(
            pending.read_text(encoding="utf-8")
        )

        return complete_transaction(
            root,
            journal,
        )


def persist_review_decisions(
    dataset_csv: str | Path,
    leakage_csv: str | Path,
    package_path: str | Path,
    adjudication_path: str | Path,
    comments_path: str | Path,
    candidate_cases: list[GoldenTestCase],
    screening_cases: list[GoldenTestCase],
    report: LeakageReport,
) -> ReviewTransactionResult:
    """Validate both imports before persisting decisions."""

    package_path = Path(package_path).resolve()

    adjudication_path = Path(
        adjudication_path
    ).resolve()

    comments_path = Path(comments_path).resolve()

    dataset_csv = Path(dataset_csv).resolve()
    leakage_csv = Path(leakage_csv).resolve()

    root = package_path.parent

    validate_artifact_paths(
        root,
        package_path,
        adjudication_path,
        comments_path,
    )

    if dataset_csv == leakage_csv:

        raise ReviewTransactionError(
            "Review CSV paths must be distinct"
        )

    with exclusive_import_lock(root):

        pending = (
            transaction_root(root)
            / "pending.json"
        )

        if pending.exists():

            raise ReviewTransactionError(
                "Pending transaction requires recovery"
            )

        paths = (
            package_path,
            adjudication_path,
            comments_path,
        )

        before = {
            path: read_optional(path)
            for path in paths
        }

        csv_before = {
            path: path.read_bytes()
            for path in (dataset_csv, leakage_csv)
        }

        package = load_review_package(
            package_path
        )

        adjudications = load_leakage_adjudications(
            adjudication_path
        )

        existing_comments = load_existing_comments(
            comments_path,
            package,
        )

        dataset_result = import_dataset_review_csv(
            dataset_csv,
            package,
            candidate_cases,
            existing_comments=existing_comments,
        )

        leakage_result = import_leakage_review_csv(
            leakage_csv,
            screening_cases,
            report,
            adjudications,
        )

        comments_changed = sum(
            existing_comments.get(case_id) != comment
            for case_id, comment in (
                dataset_result.reviewer_comments.items()
            )
        )

        comments_payload = build_comments_artifact(
            dataset_result.package,
            dataset_result.reviewer_comments,
        )

        # Recheck source files after validation.
        for path, original in before.items():

            if read_optional(path) != original:

                raise ReviewTransactionError(
                    f"Review source changed: {path.name}"
                )

        for path, original in csv_before.items():

            if path.read_bytes() != original:

                raise ReviewTransactionError(
                    f"Review CSV changed: {path.name}"
                )

        changed = (
            dataset_result.changed_decisions
            + leakage_result.changed_decisions
            + comments_changed
        )

        if changed == 0:

            return ReviewTransactionResult(
                status="verified",
                transaction_id=None,
                dataset_decisions_changed=0,
                leakage_decisions_changed=0,
                comments_changed=0,
            )

        after = {
            package_path: json_bytes(
                dataset_result.package.to_dict()
            ),
            adjudication_path: json_bytes(
                leakage_result.adjudications.model_dump(
                    mode="json"
                )
            ),
            comments_path: json_bytes(
                comments_payload
            ),
        }

        journal = make_transaction(
            before,
            after,
        )

        # Journal must exist before any artifact changes.
        atomic_write_bytes(
            pending,
            json_bytes(journal),
        )

        transaction_id = complete_transaction(
            root,
            journal,
        )

        return ReviewTransactionResult(
            status="committed",
            transaction_id=transaction_id,
            dataset_decisions_changed=(
                dataset_result.changed_decisions
            ),
            leakage_decisions_changed=(
                leakage_result.changed_decisions
            ),
            comments_changed=comments_changed,
        )
