"""Compare the local dataset with the recorded 2026-12-08 experiment."""

import hashlib
import json
from pathlib import Path

from pokegen.dataset import load_table
from pokegen.provenance import file_hash


def main() -> None:
    data = Path("data/raw")
    reference = json.loads(Path("reference/experiment-20261208.json").read_text())
    df = load_table(data, "species_gen", False)
    digest = hashlib.sha256()
    for row in df.itertuples():
        digest.update(row.page_id.encode())
        with (data / row.image_path).open("rb") as image:
            while chunk := image.read(1024 * 1024):
                digest.update(chunk)
    checks = {
        "dataset_csv_sha256": file_hash(data / "dataset.csv"),
        "base_image_ids_and_content_sha256": digest.hexdigest(),
    }
    mismatches = [key for key, value in checks.items() if value != reference[key]]
    if mismatches:
        raise SystemExit("Reference mismatch: " + ", ".join(mismatches))
    print(f"Reference matches: dataset.csv and {len(df)} base-form images")
    print("Historical pretrained-weight hash was not recorded and cannot be checked.")


if __name__ == "__main__":
    main()
