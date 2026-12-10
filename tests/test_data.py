import pandas as pd

from campus_locator.data import validate_annotations


def valid_frame():
    return pd.DataFrame({
        "filename": ["a.jpg", "b.jpg"],
        "timestamp": ["10:00", "10:05"],
        "latitude": [17.4, 17.5],
        "longitude": [78.3, 78.4],
        "angle": [20, 180],
        "Region_ID": [1, 15],
    })


def test_valid_annotations_pass():
    assert validate_annotations(valid_frame()).valid


def test_missing_columns_are_reported():
    report = validate_annotations(pd.DataFrame({"filename": ["a.jpg"]}))
    assert not report.valid
    assert "Missing required columns" in report.errors[0]


def test_invalid_region_id_is_reported():
    frame = valid_frame()
    frame.loc[0, "Region_ID"] = 16
    report = validate_annotations(frame)
    assert not report.valid
    assert any("Region_ID" in error for error in report.errors)
