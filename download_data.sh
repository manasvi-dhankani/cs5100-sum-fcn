#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p data
cd data
source_url=https://raw.githubusercontent.com/e-apostolidis/PGL-SUM/master/data

fetch() {
    local remote_path="$1"
    local local_path="$2"
    if [[ ! -s "$local_path" ]]; then
        curl --fail --location --retry 2 "$source_url/$remote_path" -o "$local_path.part"
        mv "$local_path.part" "$local_path"
    fi
}

extract() {
    local archive="$1"
    local hdf5="${archive%.rar}.h5"
    if [[ -s "$hdf5" ]]; then
        return
    fi
    if command -v bsdtar >/dev/null; then
        bsdtar -xf "$archive"
    elif tar --version | head -n 1 | awk '/bsdtar/{found=1} END{exit !found}'; then
        tar -xf "$archive"
    else
        python - "$archive" <<'PY'
import sys
try:
    import libarchive
except ImportError:
    sys.exit("Install bsdtar, or run python -m pip install libarchive-c with libarchive available.")
libarchive.extract_file(sys.argv[1])
PY
    fi
    [[ -s "$hdf5" ]]
}

tvsum=eccv16_dataset_tvsum_google_pool5
fetch "TVSum/$tvsum.rar" "$tvsum.rar"
fetch "splits/tvsum_splits.json" "tvsum_splits.json"
extract "$tvsum.rar"

if [[ "${1:-}" == "--with-summe" ]]; then
    summe=eccv16_dataset_summe_google_pool5
    fetch "SumMe/$summe.rar" "$summe.rar"
    fetch "splits/summe_splits.json" "summe_splits.json"
    extract "$summe.rar"
fi
