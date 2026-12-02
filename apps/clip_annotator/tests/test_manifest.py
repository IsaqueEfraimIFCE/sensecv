import json

import pytest

from clip_annotator import manifest

HEADER_ROWS = [
    ["Informações:\n\nOperador: X", "", "", ""],
    ["ID", "LOCAL DA CAPTURA", "POSIÇÃO\nOBSTÁCULO", "ORIENTAÇÃO\nDESVIO", "DESCRIÇÃO"],
]


def _sheet(tmp_path, name, rows, header=HEADER_ROWS):
    import csv

    path = tmp_path / f"{name}.csv"
    with open(path, "w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(header + rows)
    return path


def test_side_of_reads_the_sheet_vocabulary():
    assert manifest.side_of("PARA ESQUERDA") == "esquerda"
    assert manifest.side_of(" para direita ") == "direita"
    assert manifest.side_of("SEM DESVIO") is None
    assert manifest.side_of("PARADA") is None
    assert manifest.side_of("") is None
    assert manifest.side_of("-") is None


def test_collection_of_sheet_name():
    assert manifest.collection_of("Coleta-08-21-2026 - UFC-PICI.csv") == "SenseCV-08-21-2026-UFC-PICI"
    assert (manifest.collection_of("Coleta-09-10-2026 - UNIFOR-ISAQUE-PENDENTE.csv")
            == "SenseCV-09-10-2026-UNIFOR-ISAQUE")
    with pytest.raises(ValueError):
        manifest.collection_of("Coletas realizadas.csv")


def test_parse_sheet_finds_an_offset_header(tmp_path):
    header = [["", "Informações:", "", ""], ["", "ID", "LOCAL", "POSIÇÃO\nOBSTACULO", "DESVIO"]]
    path = _sheet(tmp_path, "Coleta-06-06-2026 - IFCE",
                  [["", "1", "Corredor", "DIREITA", "PARA ESQUERDA"],
                   ["", "2", "Corredor", "LIVRE", "SEM DESVIO"]], header)
    assert manifest.parse_sheet(path) == {1: "esquerda", 2: None}


def test_build_maps_rows_to_clip_ids(tmp_path):
    _sheet(tmp_path, "Coleta-08-26-2026 - UECE",
           [["1", "B", "DIREITA", "PARA ESQUERDA", ""], ["2", "B", "LIVRE", "SEM DESVIO", ""],
            ["3", "B", "ESQUERDA", "PARA DIREITA", ""]])
    recordings = {"SenseCV-08-26-2026-UECE": ["01", "02", "03"]}
    sides, notes = manifest.build(tmp_path, recordings)
    assert sides == {"SenseCV-08-26-2026-UECE__01": "esquerda", "SenseCV-08-26-2026-UECE__03": "direita"}
    assert notes == []


def test_build_maps_renumbered_recordings_by_order(tmp_path):
    # UNIFOR-ISAQUE: the sheet counts 1..3, the phone folders are 41..43.
    _sheet(tmp_path, "Coleta-09-10-2026 - UNIFOR-ISAQUE-PENDENTE",
           [["1", "B", "", "", ""], ["2", "B", "DIREITA", "PARA ESQUERDA", ""], ["3", "B", "", "", ""]])
    sides, notes = manifest.build(tmp_path, {"SenseCV-09-10-2026-UNIFOR-ISAQUE": ["41", "42", "43"]})
    assert sides == {"SenseCV-09-10-2026-UNIFOR-ISAQUE__42": "esquerda"}
    assert any("by order" in n for n in notes)


def test_build_skips_unknown_collections_and_rows(tmp_path):
    _sheet(tmp_path, "Coleta-01-01-2026 - NOWHERE", [["1", "B", "D", "PARA DIREITA", ""]])
    _sheet(tmp_path, "Coleta-02-01-2026 - X", [["1", "B", "D", "PARA DIREITA", ""],
                                               ["9", "B", "D", "PARA DIREITA", ""]])
    sides, notes = manifest.build(tmp_path, {"SenseCV-02-01-2026-X": ["01", "02"]})
    assert sides == {"SenseCV-02-01-2026-X__01": "direita"}
    assert any("NOWHERE" in n for n in notes)
    assert any("09" in n for n in notes)


def test_load_validates(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"SenseCV-01-01-2026-A__01": "direita"}), encoding="utf-8")
    assert manifest.load(good) == {"SenseCV-01-01-2026-A__01": "direita"}
    assert manifest.load(tmp_path / "absent.json") == {}
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"SenseCV-01-01-2026-A__01": "cima"}), encoding="utf-8")
    with pytest.raises(ValueError):
        manifest.load(bad)
    with pytest.raises(ValueError):
        manifest.validate({"../etc": "direita"})


def test_bundled_file_is_valid():
    sides = manifest.load()
    assert sides, "data/manifest_deviations.json should be bundled"
    assert set(sides.values()) <= {"esquerda", "direita"}
