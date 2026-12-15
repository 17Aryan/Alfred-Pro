"""Create a manifest for the sample golden dataset."""

from pathlib import Path

from alfred_pro.datasets.versioning import (
    create_manifest,
    save_manifest,
    verify_manifest,
)


def main():
    root = Path(__file__).resolve().parents[1]

    dataset_path = (
        root / "datasets" / "golden" / "sample_v1.json"
    )

    manifest_path = (
        root / "datasets" / "golden" / "manifest.json"
    )

    manifest = create_manifest(
        dataset_path=dataset_path,
        dataset_name="alfred-golden",
        source="Synthetic educational dataset",
        description="Initial Phase 2 sample dataset",
    )

    save_manifest(manifest, manifest_path)

    verified = verify_manifest(
        dataset_path, manifest_path
    )

    print(f"Dataset: {manifest.dataset_name}")
    print(f"Version: {manifest.dataset_version}")
    print(f"Records: {manifest.record_count}")
    print(f"SHA256: {manifest.sha256}")
    print(f"Verified: {verified}")


if __name__ == "__main__":
    main()
