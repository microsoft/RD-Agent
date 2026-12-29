from pathlib import Path

import pandas as pd
import pytest

from rdagent.scenarios.data_science.debug.data import JsonReducer, create_debug_data


@pytest.mark.offline
def test_json_reducer_extracts_filename_from_unnamed_key() -> None:
    assert JsonReducer().extract_filename({"id": "img_001.jpg"}) == "img_001.jpg"


@pytest.mark.offline
def test_debug_sample_keeps_files_referenced_by_sampled_rows(tmp_path: Path) -> None:
    data = tmp_path / "images"
    assets = data / "assets"
    assets.mkdir(parents=True)
    (data / "train.csv").write_text("image_id,mask\ncat,cat-mask.png\ndog,dog-mask.png\n", encoding="utf-8")
    (data / "test.csv").write_text("filename\nfox.jpg\n", encoding="utf-8")
    (data / "sample_submission.csv").write_text("filename\nunused.jpg\n", encoding="utf-8")
    for name in ("cat.jpg", "cat-mask.png", "dog.jpg", "dog-mask.png", "fox.jpg", "unused.jpg"):
        (assets / name).touch()

    create_debug_data("images", tmp_path, min_num=1)

    sample = tmp_path / "sample" / "images"
    train = pd.read_csv(sample / "train.csv")
    assert len(train) == 1
    assert {file.name for file in (sample / "assets").iterdir()} == {
        f"{train.loc[0, 'image_id']}.jpg",
        train.loc[0, "mask"],
        "fox.jpg",
    }
