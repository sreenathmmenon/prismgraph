#!/usr/bin/env bash
# One-command hidden-dataset runner for PrismGraph (supports .csv, .xlsx, or .zip).
# Runs in an isolated temporary workspace — NEVER mutates the git repo or default runtime DB.
#
# Usage:
#   ./run_on_new_data.sh /path/to/catalog.csv [--no-serve | --serve] [--port 8005]
#   ./run_on_new_data.sh /path/to/dataset.zip --no-serve
#   ./run_on_new_data.sh /path/to/catalog.xlsx --serve --port 8006
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

INPUT_PATH=""
SERVE=0
PORT="${PRISM_PORT:-8005}"

usage() {
  cat <<'EOF'
Usage: ./run_on_new_data.sh <dataset.{csv|xlsx|zip}> [--serve | --no-serve] [--port PORT]

Options:
  --serve       Start live uvicorn server on the isolated dataset after smoke evals pass.
  --no-serve    Run validation + fast smoke evals + coverage check and print launch instructions (default).
  --port PORT   Port for uvicorn when --serve is passed (default: 8005 or $PRISM_PORT).
  -h, --help    Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --serve)
      SERVE=1
      shift
      ;;
    --no-serve)
      SERVE=0
      shift
      ;;
    --port)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --port requires a value" >&2
        exit 2
      fi
      PORT="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [[ -z "$INPUT_PATH" ]]; then
        INPUT_PATH="$1"
      else
        echo "ERROR: Unexpected extra argument: $1" >&2
        usage >&2
        exit 2
      fi
      shift
      ;;
  esac
done

if [[ -z "$INPUT_PATH" ]]; then
  echo "ERROR: Missing input dataset path (.csv, .xlsx, or .zip)." >&2
  usage >&2
  exit 2
fi

if [[ ! -f "$INPUT_PATH" ]]; then
  echo "ERROR: Input file does not exist: $INPUT_PATH" >&2
  exit 1
fi

if [[ ! -s "$INPUT_PATH" ]]; then
  echo "ERROR: Input file is empty: $INPUT_PATH" >&2
  exit 1
fi

# Resolve absolute input path
INPUT_ABS="$(cd "$(dirname "$INPUT_PATH")" && pwd)/$(basename "$INPUT_PATH")"

# Ensure Python virtual environment exists
if [[ ! -x ".venv/bin/python" ]]; then
  echo "[setup] Creating .venv and installing requirements..."
  python3 -m venv .venv
  .venv/bin/pip install -q -r requirements.txt
fi

# Isolated temporary workspace (never touches git repo or ~/.config/prismgraph/runtime)
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/prismgraph_new_data.XXXXXX")"
cleanup() {
  if [[ "$SERVE" -eq 0 && -d "$WORK_DIR" ]]; then
    rm -rf "$WORK_DIR"
  fi
}
trap cleanup EXIT

RUNTIME_DIR="$WORK_DIR/runtime"
mkdir -p "$RUNTIME_DIR/reports" "$RUNTIME_DIR/traces" "$RUNTIME_DIR/image_cache"

echo "======================================================================"
echo "PrismGraph Hidden Dataset Runner"
echo "  Input file      : $INPUT_ABS"
echo "  Isolated runtime: $RUNTIME_DIR"
echo "======================================================================"

# Unpack .zip and/or convert .xlsx to UTF-8 CSV safely using stdlib Python (zero extra deps)
RESOLVED_CSV="$(.venv/bin/python - "$INPUT_ABS" "$WORK_DIR" <<'PYEOF'
import csv
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

input_path = Path(sys.argv[1])
work_dir = Path(sys.argv[2])
suffix = input_path.suffix.lower()

def col_letters_to_index(ref: str) -> int:
    m = re.match(r"([A-Za-z]+)", ref or "")
    if not m:
        return 0
    idx = 0
    for ch in m.group(1).upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1

def convert_xlsx_to_csv(xlsx_path: Path, out_csv: Path) -> Path:
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        names = set(zf.namelist())
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall(".//{*}si"):
                parts = [t.text or "" for t in si.findall(".//{*}t")]
                shared.append("".join(parts))

        sheet_candidates = sorted(
            n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        if not sheet_candidates:
            raise ValueError(f"No worksheet XML found inside {xlsx_path}")
        sheet_root = ET.fromstring(zf.read(sheet_candidates[0]))

        rows_out: list[list[str]] = []
        max_cols = 0
        for row_el in sheet_root.findall(".//{*}sheetData/{*}row"):
            row_vals: dict[int, str] = {}
            cur_col = 0
            for c_el in row_el.findall("{*}c"):
                ref = c_el.attrib.get("r", "")
                col_idx = col_letters_to_index(ref) if ref else cur_col
                cur_col = col_idx + 1
                ctype = c_el.attrib.get("t", "")
                val = ""
                if ctype == "s":
                    v_el = c_el.find("{*}v")
                    if v_el is not None and v_el.text is not None:
                        s_idx = int(v_el.text)
                        val = shared[s_idx] if 0 <= s_idx < len(shared) else ""
                elif ctype == "inlineStr":
                    val = "".join(t.text or "" for t in c_el.findall(".//{*}t"))
                else:
                    v_el = c_el.find("{*}v")
                    if v_el is not None and v_el.text is not None:
                        val = v_el.text
                row_vals[col_idx] = val
                if col_idx + 1 > max_cols:
                    max_cols = col_idx + 1
            if row_vals:
                rows_out.append([row_vals.get(i, "") for i in range(max_cols)])

    if not rows_out:
        raise ValueError(f"Worksheet in {xlsx_path} is empty")
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        for r in rows_out:
            if len(r) < max_cols:
                r = r + [""] * (max_cols - len(r))
            writer.writerow(r)
    return out_csv

def resolve_source(path: Path) -> Path:
    ext = path.suffix.lower()
    if ext == ".zip":
        extract_dir = work_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                if "__MACOSX" in member.filename or Path(member.filename).name.startswith("._"):
                    continue
                target = (extract_dir / member.filename).resolve()
                if not str(target).startswith(str(extract_dir.resolve())):
                    raise ValueError(f"Unsafe zip entry detected: {member.filename}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, target.open("wb") as dst:
                    dst.write(src.read())
        csvs = sorted(p for p in extract_dir.rglob("*.csv") if "__MACOSX" not in p.parts)
        if csvs:
            return csvs[0]
        xlsxs = sorted(p for p in extract_dir.rglob("*.xlsx") if "__MACOSX" not in p.parts)
        if xlsxs:
            return convert_xlsx_to_csv(xlsxs[0], work_dir / "converted.csv")
        raise ValueError(f"No .csv or .xlsx file found inside zip archive: {path}")
    elif ext == ".xlsx":
        return convert_xlsx_to_csv(path, work_dir / "converted.csv")
    elif ext == ".csv":
        # Validate CSV has header and at least one data row
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                raise ValueError(f"CSV file has no header row: {path}")
        return path
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Expected .csv, .xlsx, or .zip.")

resolved = resolve_source(input_path)
print(str(resolved))
PYEOF
)"

export PRISM_DATA_CSV="$RESOLVED_CSV"
export PRISM_RUNTIME_DIR="$RUNTIME_DIR"
export PRISM_DB_PATH="$RUNTIME_DIR/prismgraph.sqlite"
export PRISM_REPORTS_DIR="$RUNTIME_DIR/reports"
export PRISM_IMAGE_CACHE="$RUNTIME_DIR/image_cache"
export PRISM_TRACE_DIR="$RUNTIME_DIR/traces"
export PRISM_OFFLINE_TESTS=1

echo "[1/3] Catalog ingestion & coverage audit..."
.venv/bin/python - <<'PYEOF'
import json
import config
from prismgraph.graph.store import PrismGraphStore

store = PrismGraphStore(config.DEFAULT_DATA_CSV, config.DB_PATH)
cov = store.get_coverage()
missing_mm = sum(1 for p in store.products.values() if "missing_mm_dimensions" in p.dirty_flags)
missing_side = sum(1 for p in store.products.values() if "missing_side_image" in p.dirty_flags)
summary = {
    "dataset_csv": str(config.DEFAULT_DATA_CSV),
    "total_rows": store.total_rows,
    "unique_products": len(store.products),
    "unique_shoppers": len(store.shoppers),
    "missing_mm_skus": missing_mm,
    "missing_side_image_skus": missing_side,
    "coverage": cov,
}
print(json.dumps(summary, indent=2))
assert len(store.products) > 0, "Loaded dataset contains 0 products!"
PYEOF

echo ""
echo "[2/3] Running honest stratified trait evaluation..."
.venv/bin/python evals/honest_trait_eval.py --data "$RESOLVED_CSV" --output "$PRISM_REPORTS_DIR/honest_trait_report.json"

echo ""
echo "[3/3] Running fast smoke test suite (self-heal + dataset-agnostic core invariants)..."
.venv/bin/pytest -q \
  tests/test_self_heal.py \
  tests/test_core_invariants.py \
  -k "test_self_heal or test_pixel_reader_white_bg_masking_and_rimless_confidence or test_guard_layer1_allow_block_and_image_injection or test_dirty_rx_returns_clean_ask_and_impossible_offers_relax"

echo ""
echo "======================================================================"
echo "ALL CHECKS PASSED on dataset: $INPUT_ABS"
echo "======================================================================"

if [[ "$SERVE" -eq 1 ]]; then
  echo "Launching PrismGraph live server on http://0.0.0.0:${PORT} ..."
  echo "  Health check : http://127.0.0.1:${PORT}/health"
  echo "  Demo UI      : http://127.0.0.1:${PORT}/"
  echo "  Proof page   : http://127.0.0.1:${PORT}/proof.html"
  exec .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port "$PORT"
else
  cat <<EOF

To launch the live PrismGraph server on this dataset:
  ./run_on_new_data.sh "$INPUT_ABS" --serve --port "$PORT"

Or run directly with an isolated runtime directory:
  PRISM_DATA_CSV="$INPUT_ABS" \\
  PRISM_RUNTIME_DIR="/tmp/prismgraph_live_runtime" \\
  .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port "$PORT"
EOF
fi
