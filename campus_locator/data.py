from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = (
    "filename",
    "timestamp",
    "latitude",
    "longitude",
    "angle",
    "Region_ID",
)


@dataclass(frozen=True)
class ValidationReport:
    rows: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return not self.errors


def validate_annotations(
    frame: pd.DataFrame,
    image_dir: str | Path | None = None,
    check_images: bool = False,
) -> ValidationReport:
    errors = []
    warnings = []

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        errors.append("Missing required columns: " + ", ".join(missing))
        return ValidationReport(len(frame), tuple(errors), tuple(warnings))

    if frame.empty:
        errors.append("Annotation file contains no rows.")

    if frame["filename"].isna().any():
        errors.append("filename contains missing values.")

    if frame["filename"].duplicated().any():
        warnings.append("Duplicate filenames are present.")

    for column in ("latitude", "longitude", "angle", "Region_ID"):
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any():
            errors.append(f"{column} contains missing or non-numeric values.")

    regions = pd.to_numeric(frame["Region_ID"], errors="coerce").dropna()
    invalid_regions = regions[(regions < 1) | (regions > 15) | (regions % 1 != 0)]
    if not invalid_regions.empty:
        errors.append("Region_ID must contain integer labels from 1 through 15.")

    if check_images:
        if image_dir is None:
            errors.append("image_dir is required when check_images=True.")
        else:
            root = Path(image_dir)
            missing_images = [
                str(name) for name in frame["filename"].dropna()
                if not (root / str(name)).is_file()
            ]
            if missing_images:
                preview = ", ".join(missing_images[:5])
                errors.append(
                    f"{len(missing_images)} image file(s) are missing; examples: {preview}"
                )

    return ValidationReport(len(frame), tuple(errors), tuple(warnings))
