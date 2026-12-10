
import argparse
import hashlib
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
LABELS = {"NORMAL": 0, "PNEUMONIA": 1}


def get_patient_group(path):
    # Extract complete patient ID, e.g. person123
    match = re.search(r"(person\d+)", path.name.lower())

    if match:
        return match.group(1)

    # Fallback where patient ID is not encoded in filename.
    return path.stem.lower()


def get_hash(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def collect_images(root):
    rows = []

    for source_split in ["train", "val", "test"]:
        split_dir = root / source_split

        if not split_dir.exists():
            raise FileNotFoundError(split_dir)

        for class_name, label in LABELS.items():
            folder = split_dir / class_name

            if not folder.exists():
                raise FileNotFoundError(folder)

            for path in folder.rglob("*"):
                if path.suffix.lower() not in IMAGE_EXTS:
                    continue

                rows.append({
                    "path": str(path.resolve()),
                    "label": label,
                    "class_name": class_name,
                    "source_split": source_split,
                    "patient_group": get_patient_group(path),
                    "sha256": get_hash(path),
                })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        default="datasets/raw/chest_xray"
    )

    parser.add_argument(
        "--output",
        default="datasets/processed/manifest.csv"
    )

    args = parser.parse_args()

    root = Path(args.data_root)

    df = collect_images(root)

    print("Original image count:", len(df))

    # Check duplicate images with conflicting labels.
    conflicts = df.groupby("sha256")["label"].nunique()

    if (conflicts > 1).any():
        raise ValueError(
            "Identical image hashes have conflicting labels. "
            "Inspect these records before continuing."
        )

    # Remove exact duplicate images across all original folders.
    df = df.drop_duplicates(
        subset="sha256",
        keep="first"
    ).reset_index(drop=True)

    print("Images after deduplication:", len(df))

    if df["label"].nunique() != 2:
        raise ValueError("Both classes are required.")

    # Stage 1: approximately 2/3 development and 1/3 test.
    first_split = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    development_idx, test_idx = next(
        first_split.split(
            df,
            df["label"],
            groups=df["patient_group"]
        )
    )

    development = df.iloc[development_idx].copy()
    test = df.iloc[test_idx].copy()

    # Stage 2: divide development into train and validation.
    second_split = StratifiedGroupKFold(
        n_splits=2,
        shuffle=True,
        random_state=42
    )

    train_idx, val_idx = next(
        second_split.split(
            development,
            development["label"],
            groups=development["patient_group"]
        )
    )

    train = development.iloc[train_idx].copy()
    val = development.iloc[val_idx].copy()

    train["split"] = "train"
    val["split"] = "val"
    test["split"] = "test"

    manifest = pd.concat(
        [train, val, test],
        ignore_index=True
    )

    # Verify patient-group isolation.
    groups = {
        name: set(manifest.loc[
            manifest["split"] == name,
            "patient_group"
        ])
        for name in ["train", "val", "test"]
    }

    assert not (groups["train"] & groups["val"])
    assert not (groups["train"] & groups["test"])
    assert not (groups["val"] & groups["test"])

    # Verify exact duplicate isolation.
    hashes = {
        name: set(manifest.loc[
            manifest["split"] == name,
            "sha256"
        ])
        for name in ["train", "val", "test"]
    }

    assert not (hashes["train"] & hashes["val"])
    assert not (hashes["train"] & hashes["test"])
    assert not (hashes["val"] & hashes["test"])

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    manifest.to_csv(output, index=False)

    print("\nFINAL DATASET DISTRIBUTION")

    print(
        manifest.groupby(
            ["split", "class_name"]
        ).size().unstack(fill_value=0)
    )

    print("\nPATIENT OVERLAP")
    print("Train-Val:", len(groups["train"] & groups["val"]))
    print("Train-Test:", len(groups["train"] & groups["test"]))
    print("Val-Test:", len(groups["val"] & groups["test"]))

    print("\nDUPLICATE IMAGE OVERLAP")
    print("Train-Val:", len(hashes["train"] & hashes["val"]))
    print("Train-Test:", len(hashes["train"] & hashes["test"]))
    print("Val-Test:", len(hashes["val"] & hashes["test"]))

    print("\nSUCCESS: Grouped dataset manifest saved.")
    print(output.resolve())


if __name__ == "__main__":
    main()
