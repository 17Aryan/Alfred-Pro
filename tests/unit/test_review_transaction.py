"""Tests for recoverable human review transactions."""

import json

import pytest

from alfred_pro.datasets import review_transaction as tx


@pytest.fixture
def artifacts(tmp_path):

    root = tmp_path / "reviews"
    root.mkdir()

    package = root / "batch_test_review_package.json"

    adjudications = (
        root / "batch_test_adjudications.json"
    )

    comments = root / "batch_test_comments.json"

    package.write_bytes(b'{"decision":"pending"}')

    adjudications.write_bytes(
        b'{"decision":"pending"}'
    )

    before = {
        package: package.read_bytes(),
        adjudications: adjudications.read_bytes(),
        comments: None,
    }

    after = {
        package: b'{"decision":"approved"}',
        adjudications: b'{"decision":"distinct_cases"}',
        comments: b'{"comments":{}}',
    }

    return root, before, after


def prepare_journal(root, before, after):

    journal = tx.make_transaction(
        before,
        after,
    )

    pending = (
        tx.transaction_root(root)
        / "pending.json"
    )

    tx.atomic_write_bytes(
        pending,
        tx.json_bytes(journal),
    )

    return journal, pending


def test_atomic_write_creates_complete_file(tmp_path):

    path = tmp_path / "artifact.json"

    tx.atomic_write_bytes(path, b'{"valid":true}')

    assert json.loads(path.read_bytes()) == {
        "valid": True
    }


def test_atomic_write_replaces_existing_file(tmp_path):

    path = tmp_path / "artifact.json"

    path.write_bytes(b"original")

    tx.atomic_write_bytes(path, b"updated")

    assert path.read_bytes() == b"updated"


def test_temporary_files_cleaned(tmp_path):

    tx.atomic_write_bytes(
        tmp_path / "artifact.json",
        b"content",
    )

    assert not list(tmp_path.glob("*.tmp"))


def test_failed_replace_preserves_original(
    tmp_path, monkeypatch
):

    path = tmp_path / "artifact.json"

    path.write_bytes(b"original")

    def fail(*args, **kwargs):
        raise OSError("Synthetic replace failure")

    monkeypatch.setattr(tx.os, "replace", fail)

    with pytest.raises(OSError):

        tx.atomic_write_bytes(
            path,
            b"updated",
        )

    assert path.read_bytes() == b"original"

    assert not list(tmp_path.glob("*.tmp"))


def test_exclusive_lock_created_and_removed(tmp_path):

    state = tx.transaction_root(tmp_path)

    with tx.exclusive_import_lock(tmp_path):

        assert (state / "import.lock").exists()

    assert not (state / "import.lock").exists()


def test_competing_import_rejected(tmp_path):

    with tx.exclusive_import_lock(tmp_path):

        with pytest.raises(
            tx.ReviewTransactionError,
            match="Another review import",
        ):

            with tx.exclusive_import_lock(tmp_path):
                pytest.fail("Competing lock acquired")


def test_lock_removed_after_exception(tmp_path):

    with pytest.raises(RuntimeError):

        with tx.exclusive_import_lock(tmp_path):

            raise RuntimeError("Synthetic failure")

    assert not (
        tx.transaction_root(tmp_path)
        / "import.lock"
    ).exists()


def test_active_transaction_blocks_consumption(tmp_path):

    with tx.exclusive_import_lock(tmp_path):

        with pytest.raises(
            tx.ReviewTransactionError,
            match="Unfinished or active",
        ):

            tx.require_no_pending_transaction(
                tmp_path
            )


def test_clean_transaction_state_accepted(tmp_path):

    tx.require_no_pending_transaction(tmp_path)


def test_complete_transaction_persists_all_files(
    artifacts,
):

    root, before, after = artifacts

    journal, pending = prepare_journal(
        root, before, after
    )

    transaction_id = tx.complete_transaction(
        root,
        journal,
    )

    assert transaction_id == journal["transaction_id"]

    for path, expected in after.items():

        assert path.read_bytes() == expected

    assert not pending.exists()


def test_transaction_history_preserves_original_bytes(
    artifacts,
):

    root, before, after = artifacts

    journal, _ = prepare_journal(
        root, before, after
    )

    transaction_id = tx.complete_transaction(
        root, journal
    )

    history = (
        tx.transaction_root(root)
        / "history"
        / f"{transaction_id}.json"
    )

    saved = json.loads(history.read_bytes())

    decoded = tx.validate_transaction(root, saved)

    for path, (original, intended) in decoded.items():

        assert original == before[path]
        assert intended == after[path]


def test_pending_transaction_blocks_consumption(
    artifacts,
):

    root, before, after = artifacts

    prepare_journal(root, before, after)

    with pytest.raises(
        tx.ReviewTransactionError,
        match="Unfinished or active",
    ):

        tx.require_no_pending_transaction(root)


def test_partial_transaction_recovery(artifacts):

    root, before, after = artifacts

    journal, pending = prepare_journal(
        root, before, after
    )

    first = next(iter(after))

    tx.atomic_write_bytes(first, after[first])

    recovered = tx.recover_review_transaction(root)

    assert recovered == journal["transaction_id"]

    for path, expected in after.items():

        assert path.read_bytes() == expected

    assert not pending.exists()


def test_recovery_without_pending_transaction(tmp_path):

    assert tx.recover_review_transaction(
        tmp_path
    ) is None


def test_repeated_recovery_is_idempotent(artifacts):

    root, before, after = artifacts

    prepare_journal(root, before, after)

    assert tx.recover_review_transaction(root)

    assert tx.recover_review_transaction(root) is None

    history = tx.transaction_root(root) / "history"

    assert len(list(history.glob("*.json"))) == 1


def test_unexpected_source_change_blocks_recovery(
    artifacts,
):

    root, before, after = artifacts

    _, pending = prepare_journal(
        root, before, after
    )

    first = next(iter(before))

    first.write_bytes(b"unexpected modification")

    with pytest.raises(
        tx.ReviewTransactionError,
        match="Transaction source changed",
    ):

        tx.recover_review_transaction(root)

    assert pending.exists()

    assert first.read_bytes() == (
        b"unexpected modification"
    )

    for path, original in before.items():

        if path != first:

            assert tx.read_optional(path) == original


def test_corrupted_journal_rejected(artifacts):

    root, before, after = artifacts

    journal, _ = prepare_journal(
        root, before, after
    )

    journal["files"][0]["after_sha256"] = "0" * 64

    with pytest.raises(
        tx.ReviewTransactionError,
        match="journal checksum mismatch",
    ):

        tx.complete_transaction(root, journal)


def test_unsafe_destination_rejected(artifacts):

    root, before, after = artifacts

    journal = tx.make_transaction(before, after)

    journal["files"][0]["filename"] = "../registry.json"

    journal.pop("journal_sha256")

    journal["journal_sha256"] = tx.sha256_bytes(
        tx.json_bytes(journal)
    )

    with pytest.raises(
        tx.ReviewTransactionError,
        match="Unsafe transaction filename",
    ):

        tx.validate_transaction(root, journal)


def test_duplicate_destinations_rejected(artifacts):

    root, before, after = artifacts

    journal = tx.make_transaction(before, after)

    journal["files"][1]["filename"] = (
        journal["files"][0]["filename"]
    )

    journal.pop("journal_sha256")

    journal["journal_sha256"] = tx.sha256_bytes(
        tx.json_bytes(journal)
    )

    with pytest.raises(
        tx.ReviewTransactionError,
        match="Invalid transaction destination",
    ):

        tx.validate_transaction(root, journal)


def test_interrupted_commit_can_resume(
    artifacts, monkeypatch
):

    root, before, after = artifacts

    _, pending = prepare_journal(
        root, before, after
    )

    original_write = tx.atomic_write_bytes

    calls = []

    def interrupted_write(path, content):

        calls.append(path)

        if len(calls) == 2:

            raise OSError("Synthetic interruption")

        original_write(path, content)

    monkeypatch.setattr(
        tx,
        "atomic_write_bytes",
        interrupted_write,
    )

    with pytest.raises(
        OSError,
        match="Synthetic interruption",
    ):

        tx.recover_review_transaction(root)

    assert pending.exists()

    monkeypatch.setattr(
        tx,
        "atomic_write_bytes",
        original_write,
    )

    assert tx.recover_review_transaction(root)

    for path, expected in after.items():

        assert path.read_bytes() == expected


def test_artifacts_from_different_batches_rejected(
    tmp_path,
):

    with pytest.raises(
        tx.ReviewTransactionError,
        match="batch mismatch",
    ):

        tx.validate_artifact_paths(
            tmp_path,
            tmp_path / "batch_a_review_package.json",
            tmp_path / "batch_b_adjudications.json",
            tmp_path / "batch_a_comments.json",
        )


def test_transaction_result_never_authorizes_release():

    result = tx.ReviewTransactionResult(
        status="committed",
        transaction_id="synthetic",
        dataset_decisions_changed=1,
        leakage_decisions_changed=1,
        comments_changed=1,
    )

    assert not result.release_authorized
    assert not result.registry_modified
