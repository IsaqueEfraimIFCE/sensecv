"""Which clips are deviations, according to each collection's Coleta sheet.

Every collection on Drive has a ``Coleta-<MM-DD-YYYY> - <PLACE>`` Google Sheet
with one row per recording; its ``DESVIO`` / ``ORIENTAÇÃO DESVIO`` column says
``PARA ESQUERDA``, ``PARA DIREITA``, ``SEM DESVIO`` or ``PARADA``. The automatic
cuts (``auto_cuts``) only cover the June-July collections and sometimes picked
the stop of a deviation-then-stop walk, so the list's "deviation" filter uses
this sheet as its source of truth (plus any ``desvio`` auto cut).

``build`` turns the sheets, exported as CSV, into ``data/manifest_deviations.json``
(clip id -> ``esquerda`` / ``direita``), bundled with the app:

    python -m clip_annotator.manifest --sheets <dir of Coleta-*.csv> --index index.sqlite

Sheet row ``ID`` n is recording folder ``nn``. When a collection's folders were
numbered differently (UNIFOR-ISAQUE: rows 1..30, folders 41..70) and the counts
agree, rows are matched to folders by order and a note says so.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import unicodedata
from collections import defaultdict
from pathlib import Path

from .events import is_safe_id

DEFAULT_PATH = Path(__file__).parent / "data" / "manifest_deviations.json"
SIDES = ("esquerda", "direita")
_SHEET_NAME = re.compile(r"^Coleta-(\d{2}-\d{2}-\d{4}) - (.+?)(?:\.csv)?$")
_HEADER_SEARCH_ROWS = 6


def _norm(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    return " ".join(plain.upper().split())


def side_of(value: str):
    """``PARA ESQUERDA`` -> ``esquerda``; anything that is not a deviation -> None."""
    words = _norm(value).split()
    return next((w.lower() for w in words if w.lower() in SIDES), None)


def collection_of(sheet_name: str) -> str:
    """``Coleta-08-21-2026 - UFC-PICI`` -> ``SenseCV-08-21-2026-UFC-PICI``."""
    match = _SHEET_NAME.match(Path(sheet_name).name)
    if not match:
        raise ValueError(f"{sheet_name!r} is not a Coleta-MM-DD-YYYY - PLACE sheet")
    place = re.sub(r"-PENDENTE$", "", match.group(2).strip())
    return f"SenseCV-{match.group(1)}-{place}"


def parse_sheet(path) -> dict:
    """Row id -> deviation side (or None) for one exported sheet."""
    with open(path, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    for header_at, row in enumerate(rows[:_HEADER_SEARCH_ROWS]):
        cells = [_norm(c) for c in row]
        if "ID" in cells:
            break
    else:
        raise ValueError(f"{path}: no header row with an ID column")
    id_col = cells.index("ID")
    desvio_col = next((k for k, c in enumerate(cells) if c.endswith("DESVIO")), None)
    if desvio_col is None:
        raise ValueError(f"{path}: no DESVIO column")
    sides = {}
    for row in rows[header_at + 1:]:
        if len(row) <= id_col or not row[id_col].strip().isdigit():
            continue
        sides[int(row[id_col])] = side_of(row[desvio_col]) if desvio_col < len(row) else None
    return sides


def _folder_for_rows(collection: str, row_ids, recordings, notes: list) -> dict:
    """Row id -> recording folder name."""
    direct = {i: f"{i:02d}" for i in row_ids}
    if set(direct.values()) <= set(recordings):
        return direct
    # Only a wholesale renumbering (no id matches any folder) is matched by order.
    if not set(direct.values()) & set(recordings) and len(row_ids) == len(recordings):
        notes.append(f"{collection}: sheet ids do not match folder names; matched by order")
        return dict(zip(sorted(row_ids), sorted(recordings, key=lambda r: (len(r), r))))
    known = {i: f for i, f in direct.items() if f in recordings}
    for i in sorted(set(direct) - set(known)):
        notes.append(f"{collection}: sheet row {i:02d} has no recording")
    return known


def build(sheets_dir, recordings: dict) -> tuple:
    """(clip id -> side, notes). ``recordings`` maps collection -> folder names
    in the index; sheets of other collections are reported and skipped."""
    sides, notes = {}, []
    for path in sorted(Path(sheets_dir).glob("Coleta-*.csv")):
        try:
            collection = collection_of(path.name)
        except ValueError as error:
            notes.append(str(error))
            continue
        if collection not in recordings:
            notes.append(f"{path.name}: collection {collection} is not in the index")
            continue
        rows = parse_sheet(path)
        folders = _folder_for_rows(collection, list(rows), recordings[collection], notes)
        for row_id, folder in folders.items():
            side = rows[row_id]
            if side:
                sides[f"{collection}__{folder}"] = side
    return dict(sorted(sides.items())), notes


def validate(raw) -> dict:
    """Checked copy of a loaded ``manifest_deviations.json``; raises ValueError."""
    if not isinstance(raw, dict):
        raise ValueError("manifest deviations must be a JSON object of clip id -> side")
    for clip_id, side in raw.items():
        if not is_safe_id(clip_id) or side not in SIDES:
            raise ValueError(f"bad manifest entry {clip_id!r}: {side!r}")
    return dict(raw)


def load(path=DEFAULT_PATH) -> dict:
    """Sides by clip id; an absent file means no sheet information (empty dict)."""
    path = Path(path)
    if not path.is_file():
        return {}
    return validate(json.loads(path.read_text(encoding="utf-8")))


def recordings_in_index(index_path) -> dict:
    found = defaultdict(list)
    with sqlite3.connect(index_path) as db:
        for location, recording in db.execute("SELECT location, recording FROM clips"):
            found[location].append(recording)
    return dict(found)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sheets", required=True, type=Path, help="folder of exported Coleta-*.csv")
    parser.add_argument("--index", required=True, type=Path, help="the app's index.sqlite")
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args(argv)
    sides, notes = build(args.sheets, recordings_in_index(args.index))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(sides, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    counts = {s: sum(v == s for v in sides.values()) for s in SIDES}
    print(f"{len(sides)} deviation clips -> {args.out} {counts}")
    for note in notes:
        print("  note:", note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
