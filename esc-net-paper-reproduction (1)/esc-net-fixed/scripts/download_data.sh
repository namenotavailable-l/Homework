#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${1:-all}"
DATA_ROOT="${2:-$ROOT/data}"
CACHE_DIR="${DATA_CACHE:-$DATA_ROOT/.downloads}"

mkdir -p "$DATA_ROOT" "$CACHE_DIR"

need_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Missing command: $1" >&2
    exit 1
  fi
}

need_command curl
need_command unzip
need_command tar

download() {
  local url="$1"
  local destination="$2"
  if [[ -s "$destination" ]]; then
    echo "Using cached archive: $destination"
    return
  fi
  echo "Downloading: $url"
  if ! curl --fail --location --retry 5 --retry-delay 3 --retry-all-errors \
      --continue-at - --output "$destination" "$url"; then
    echo "Download failed. Remove a corrupt partial file if necessary: $destination" >&2
    echo "If the server returns 403, use a network that permits terminal downloads or download the same URL in a browser and place it at that path." >&2
    exit 1
  fi
}

count_files() {
  find "$1" -maxdepth 1 -type f -name "$2" 2>/dev/null | wc -l | tr -d ' '
}

download_coco_stuff() {
  local target="$DATA_ROOT/coco_stuff"
  local train_archive="$CACHE_DIR/train2017.zip"
  local val_archive="$CACHE_DIR/val2017.zip"
  local stuff_archive="$CACHE_DIR/stuff_annotations_trainval2017.zip"
  mkdir -p "$target/images" "$target/annotations"

  download "https://images.cocodataset.org/zips/train2017.zip" "$train_archive"
  download "https://images.cocodataset.org/zips/val2017.zip" "$val_archive"
  download "https://images.cocodataset.org/annotations/stuff_annotations_trainval2017.zip" "$stuff_archive"

  if [[ "$(count_files "$target/images/train2017" '*.jpg')" -eq 0 ]]; then
    echo "Extracting COCO train images ..."
    unzip -q "$train_archive" -d "$target/images"
  fi
  if [[ "$(count_files "$target/images/val2017" '*.jpg')" -eq 0 ]]; then
    echo "Extracting COCO validation images ..."
    unzip -q "$val_archive" -d "$target/images"
  fi

  local unpack="$CACHE_DIR/coco_stuff_unpack"
  mkdir -p "$unpack"
  unzip -oq "$stuff_archive" -d "$unpack"
  local train_pixels val_pixels
  train_pixels="$(find "$unpack" -type f -name '*train2017*pixelmaps*.zip' | head -n 1)"
  val_pixels="$(find "$unpack" -type f -name '*val2017*pixelmaps*.zip' | head -n 1)"
  if [[ -z "$train_pixels" || -z "$val_pixels" ]]; then
    echo "Unexpected COCO-Stuff archive structure: nested pixelmap archives were not found." >&2
    exit 1
  fi
  mkdir -p "$target/annotations/train2017" "$target/annotations/val2017"
  if [[ "$(count_files "$target/annotations/train2017" '*.png')" -eq 0 ]]; then
    echo "Extracting COCO-Stuff train masks ..."
    unzip -jq "$train_pixels" -d "$target/annotations/train2017"
  fi
  if [[ "$(count_files "$target/annotations/val2017" '*.png')" -eq 0 ]]; then
    echo "Extracting COCO-Stuff validation masks ..."
    unzip -jq "$val_pixels" -d "$target/annotations/val2017"
  fi

  local train_images train_masks val_images val_masks
  train_images="$(count_files "$target/images/train2017" '*.jpg')"
  train_masks="$(count_files "$target/annotations/train2017" '*.png')"
  val_images="$(count_files "$target/images/val2017" '*.jpg')"
  val_masks="$(count_files "$target/annotations/val2017" '*.png')"
  if [[ "$train_images" -eq 0 || "$train_images" -ne "$train_masks" || "$val_images" -eq 0 || "$val_images" -ne "$val_masks" ]]; then
    echo "COCO-Stuff count mismatch: train=$train_images/$train_masks, val=$val_images/$val_masks" >&2
    exit 1
  fi
  echo "COCO-Stuff ready: train=$train_images, val=$val_images, root=$target"
}

download_ade20k() {
  local target="$DATA_ROOT/ADE20K"
  local archive="$CACHE_DIR/ADEChallengeData2016.zip"
  download "http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip" "$archive"
  local unpack="$CACHE_DIR/ade20k_unpack"
  if [[ ! -d "$unpack/ADEChallengeData2016" ]]; then
    echo "Extracting ADE20K ..."
    mkdir -p "$unpack"
    unzip -q "$archive" -d "$unpack"
  fi
  mkdir -p "$target/images" "$target/annotations"
  cp -a "$unpack/ADEChallengeData2016/images/." "$target/images/"
  cp -a "$unpack/ADEChallengeData2016/annotations/." "$target/annotations/"
  local images masks
  images="$(count_files "$target/images/validation" '*.jpg')"
  masks="$(count_files "$target/annotations/validation" '*.png')"
  if [[ "$images" -eq 0 || "$images" -ne "$masks" ]]; then
    echo "ADE20K count mismatch: validation=$images/$masks" >&2
    exit 1
  fi
  echo "ADE20K ready: validation=$images, root=$target"
}

download_voc() {
  local target="$DATA_ROOT/PASCAL_VOC"
  local archive="$CACHE_DIR/VOCtrainval_11-May-2012.tar"
  download "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar" "$archive"
  local unpack="$CACHE_DIR/voc_unpack"
  if [[ ! -d "$unpack/VOCdevkit/VOC2012" ]]; then
    echo "Extracting PASCAL VOC 2012 ..."
    mkdir -p "$unpack"
    tar -xf "$archive" -C "$unpack"
  fi
  mkdir -p "$target"
  cp -a "$unpack/VOCdevkit/VOC2012/." "$target/"
  local split="$target/ImageSets/Segmentation/val.txt"
  if [[ ! -f "$split" ]]; then
    echo "VOC extraction failed: missing $split" >&2
    exit 1
  fi
  echo "PASCAL VOC ready: root=$target"
}

case "$DATASET" in
  coco-stuff|coco) download_coco_stuff ;;
  ade20k|ade) download_ade20k ;;
  voc|pascal-voc) download_voc ;;
  all)
    download_coco_stuff
    download_ade20k
    download_voc
    ;;
  context|pascal-context)
    echo "PASCAL Context annotations require the dataset's licensed download and preprocessing." >&2
    echo "See README.md; automatic download from an unofficial mirror is intentionally disabled." >&2
    exit 2
    ;;
  *)
    echo "Usage: bash scripts/download_data.sh {coco-stuff|ade20k|voc|all} [data_root]" >&2
    exit 2
    ;;
esac
