from pathlib import Path

from humidb_research.metadata import load_subject_metadata


def test_parses_historical_info_record_without_json_loader(tmp_path: Path) -> None:
    path = tmp_path / "info.json"
    path.write_text(
        "{\n screenWidth=1080,\n lenguaje='es',\n model='MI 5s'\n}\n",
        encoding="utf-8",
    )

    metadata = load_subject_metadata(path)

    assert metadata == {"screenWidth": 1080, "lenguaje": "es", "model": "MI 5s"}
