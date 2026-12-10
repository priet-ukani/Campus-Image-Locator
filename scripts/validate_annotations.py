import argparse
import sys

import pandas as pd

from campus_locator.data import validate_annotations


def main():
    parser = argparse.ArgumentParser(description="Validate Campus Image Locator annotation CSVs.")
    parser.add_argument("csv_path")
    parser.add_argument("--image-dir")
    parser.add_argument("--check-images", action="store_true")
    args = parser.parse_args()

    frame = pd.read_csv(args.csv_path)
    report = validate_annotations(
        frame,
        image_dir=args.image_dir,
        check_images=args.check_images,
    )

    print(f"Rows: {report.rows}")
    for warning in report.warnings:
        print(f"WARNING: {warning}")
    for error in report.errors:
        print(f"ERROR: {error}")

    if not report.valid:
        sys.exit(1)
    print("Annotation validation passed.")


if __name__ == "__main__":
    main()
