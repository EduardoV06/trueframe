#!/usr/bin/env python3
# scripts/download_models.py
#
# Downloads pretrained models required by TrueFrame.
#
# BRISQUE : allmodel + allrange  (LibSVM format, UT Austin LIVE lab)
# NIQE    : niqe_model_release.mat (scipy .mat format, Bovik group)
#
# Usage:
#   python download_models.py
#   python download_models.py --models-dir /custom/path

from __future__ import annotations

import argparse
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_MODELS_DIR = Path(__file__).parent / "models"

BRISQUE_ZIP_URL = (
    "http://live.ece.utexas.edu/research/quality/BRISQUE_release.zip"
)

BRISQUE_FILES_IN_ZIP = {
    "allmodel": "allmodel",
    "allrange": "allrange",
}

NIQE_MAT_URL = (
    "https://raw.githubusercontent.com/csjunxu/Bovik_NIQE_SPL2013"
    "/master/modelparameters.mat"
)
NIQE_DEST_NAME = "niqe_model_release.mat"

# Individual file mirrors used as fallback when the UT Austin zip is unavailable.
BRISQUE_GITHUB_MIRRORS = {
    "allmodel": (
        "https://raw.githubusercontent.com/dsoellinger/blind_image_quality_toolbox"
        "/master/brisque/allmodel"
    ),
    "allrange": (
        "https://raw.githubusercontent.com/dsoellinger/blind_image_quality_toolbox"
        "/master/brisque/allrange"
    ),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _download_bytes(url: str, label: str) -> bytes:
    print(f"  Downloading {label}...")
    print(f"  URL: {url}")
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            total = resp.headers.get("Content-Length")
            data  = resp.read()
        kb = len(data) / 1024
        print(f"  ✓ {kb:.1f} KB received")
        return data
    except Exception as e:
        raise RuntimeError(f"Failed to download {url}: {e}") from e


def _save(data: bytes, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f"  ✓ Saved to {dest}")


# ---------------------------------------------------------------------------
# BRISQUE download
# ---------------------------------------------------------------------------

def download_brisque(models_dir: Path) -> bool:
    """
    Downloads allmodel and allrange for BRISQUE.

    Strategy:
      1. Try the official UT Austin zip — extract only the two required files.
      2. Fall back to individual GitHub mirrors if the zip is unavailable.

    Returns True on success.
    """
    needed = {
        name: models_dir / dest
        for name, dest in BRISQUE_FILES_IN_ZIP.items()
    }

    already = {n: p for n, p in needed.items() if p.exists()}
    if len(already) == len(needed):
        for name, path in needed.items():
            print(f"  {name} already present at {path}, skipping.")
        return True

    missing = [n for n in needed if n not in already]
    print(f"\n[BRISQUE] Missing files: {missing}")

    # --- Strategy 1: official zip ---
    try:
        zip_data = _download_bytes(BRISQUE_ZIP_URL, "BRISQUE_release.zip")
        with zipfile.ZipFile(io.BytesIO(zip_data)) as zf:
            names_in_zip = zf.namelist()
            print(f"  Zip contents: {names_in_zip}")

            for zip_name, dest_name in BRISQUE_FILES_IN_ZIP.items():
                dest_path = needed[zip_name]
                if dest_path.exists():
                    print(f"  {zip_name} already present, skipping.")
                    continue

                # File may be nested in a subdirectory inside the zip
                candidates = [n for n in names_in_zip
                              if n.endswith(zip_name) or n.split('/')[-1] == zip_name]

                if not candidates:
                    raise FileNotFoundError(
                        f"'{zip_name}' not found in zip. "
                        f"Contents: {names_in_zip}"
                    )

                zip_entry = candidates[0]
                print(f"  Extracting {zip_entry} → {dest_path.name}")
                file_bytes = zf.read(zip_entry)
                _save(file_bytes, dest_path)

        print("  ✓ BRISQUE downloaded via official zip.")
        return True

    except Exception as e:
        print(f"  ✗ Official zip failed: {e}")
        print("  Trying GitHub mirrors...")

    # --- Strategy 2: individual GitHub mirrors ---
    success = True
    for name, url in BRISQUE_GITHUB_MIRRORS.items():
        dest_path = needed[name]
        if dest_path.exists():
            print(f"  {name} already present, skipping.")
            continue
        try:
            data = _download_bytes(url, name)
            _save(data, dest_path)
        except Exception as e:
            print(f"  ✗ Mirror failed for {name}: {e}")
            success = False

    return success


# ---------------------------------------------------------------------------
# NIQE download
# ---------------------------------------------------------------------------

def download_niqe(models_dir: Path) -> bool:
    dest = models_dir / NIQE_DEST_NAME
    if dest.exists():
        print(f"\n[NIQE] {NIQE_DEST_NAME} already present, skipping.")
        return True

    print("\n[NIQE]")
    try:
        data = _download_bytes(NIQE_MAT_URL, NIQE_DEST_NAME)
        _save(data, dest)
        return True
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return False


# ---------------------------------------------------------------------------
# Post-download verification
# ---------------------------------------------------------------------------

def verify_models(models_dir: Path) -> None:
    print("\n[Verification]")
    expected = ["allmodel", "allrange", NIQE_DEST_NAME]
    all_ok = True
    for name in expected:
        path = models_dir / name
        if path.exists():
            kb = path.stat().st_size / 1024
            print(f"  ✓ {name} ({kb:.1f} KB)")
        else:
            print(f"  ✗ {name} — NOT FOUND")
            all_ok = False

    if all_ok:
        print("\nAll models ready. Usage:")
        print(f"""
  from trueframe.pipeline.input_assessment import assess_input
  from PIL import Image

  img = Image.open("photo.jpg")
  result = assess_input(
      img,
      brisque_model_path="{models_dir / 'allmodel'}",
      brisque_range_path="{models_dir / 'allrange'}",
      niqe_model_path="{models_dir / NIQE_DEST_NAME}",
  )
""")
    else:
        print("\n⚠ Some models are missing. See errors above.")
        print("  Manual download:")
        print(f"    BRISQUE: {BRISQUE_ZIP_URL}")
        print(f"    NIQE:    {NIQE_MAT_URL}")
        print(f"  Place allmodel, allrange and {NIQE_DEST_NAME} in: {models_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download TrueFrame pretrained models."
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help=f"Destination directory (default: {DEFAULT_MODELS_DIR})",
    )
    parser.add_argument(
        "--brisque-only", action="store_true",
        help="Download BRISQUE only"
    )
    parser.add_argument(
        "--niqe-only", action="store_true",
        help="Download NIQE only"
    )
    args = parser.parse_args()

    models_dir: Path = args.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    print(f"Models directory: {models_dir}\n")

    ok = True

    if not args.niqe_only:
        ok &= download_brisque(models_dir)

    if not args.brisque_only:
        ok &= download_niqe(models_dir)

    verify_models(models_dir)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()