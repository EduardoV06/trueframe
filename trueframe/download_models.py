#!/usr/bin/env python3
# scripts/download_models.py  (ou trueframe/download_models.py)
#
# Baixa os modelos pré-treinados necessários para o TrueFrame.
#
# BRISQUE : allmodel + allrange  (LibSVM format, UT Austin)
# NIQE    : niqe_model_release.mat (scipy .mat format)
#
# Uso:
#   python download_models.py
#   python download_models.py --models-dir /caminho/customizado

from __future__ import annotations

import argparse
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path


# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------

DEFAULT_MODELS_DIR = Path(__file__).parent / "models"

# BRISQUE: zip oficial do UT Austin LIVE lab
BRISQUE_ZIP_URL = (
    "http://live.ece.utexas.edu/research/quality/BRISQUE_release.zip"
)

# Nomes dos arquivos dentro do zip que nos interessam
BRISQUE_FILES_IN_ZIP = {
    "allmodel": "allmodel",   # zip_path → nome_destino
    "allrange": "allrange",
}

# NIQE: repositório do grupo Bovik no GitHub
NIQE_MAT_URL = (
    "https://raw.githubusercontent.com/csjunxu/Bovik_NIQE_SPL2013"
    "/master/modelparameters.mat"
)
NIQE_DEST_NAME = "niqe_model_release.mat"

# Mirror do BRISQUE no GitHub (caso o link do UT Austin esteja fora)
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
    """Baixa uma URL e retorna os bytes. Mostra progresso simples."""
    print(f"  Baixando {label}...")
    print(f"  URL: {url}")
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            total = resp.headers.get("Content-Length")
            data  = resp.read()
        kb = len(data) / 1024
        print(f"  ✓ {kb:.1f} KB recebidos")
        return data
    except Exception as e:
        raise RuntimeError(f"Falha ao baixar {url}: {e}") from e


def _save(data: bytes, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f"  ✓ Salvo em {dest}")


# ---------------------------------------------------------------------------
# Download BRISQUE
# ---------------------------------------------------------------------------

def download_brisque(models_dir: Path) -> bool:
    """
    Baixa allmodel e allrange do BRISQUE.

    Estratégia:
      1. Tenta o zip oficial do UT Austin (extrai só os 2 arquivos)
      2. Se falhar, tenta os mirrors individuais do GitHub

    Returns True se bem-sucedido.
    """
    needed = {
        name: models_dir / dest
        for name, dest in BRISQUE_FILES_IN_ZIP.items()
    }

    already = {n: p for n, p in needed.items() if p.exists()}
    if len(already) == len(needed):
        for name, path in needed.items():
            print(f"  {name} já presente em {path}, pulando.")
        return True

    missing = [n for n in needed if n not in already]
    print(f"\n[BRISQUE] Arquivos ausentes: {missing}")

    # --- Estratégia 1: zip oficial ---
    try:
        zip_data = _download_bytes(BRISQUE_ZIP_URL, "BRISQUE_release.zip")
        with zipfile.ZipFile(io.BytesIO(zip_data)) as zf:
            # Lista o conteúdo para debug
            names_in_zip = zf.namelist()
            print(f"  Conteúdo do zip: {names_in_zip}")

            for zip_name, dest_name in BRISQUE_FILES_IN_ZIP.items():
                dest_path = needed[zip_name]
                if dest_path.exists():
                    print(f"  {zip_name} já presente, pulando.")
                    continue

                # Procura o arquivo no zip (pode estar em subpasta)
                candidates = [n for n in names_in_zip
                              if n.endswith(zip_name) or n.split('/')[-1] == zip_name]

                if not candidates:
                    raise FileNotFoundError(
                        f"'{zip_name}' não encontrado no zip. "
                        f"Conteúdo: {names_in_zip}"
                    )

                zip_entry = candidates[0]
                print(f"  Extraindo {zip_entry} → {dest_path.name}")
                file_bytes = zf.read(zip_entry)
                _save(file_bytes, dest_path)

        print("  ✓ BRISQUE baixado via zip oficial.")
        return True

    except Exception as e:
        print(f"  ✗ Zip oficial falhou: {e}")
        print("  Tentando mirrors do GitHub...")

    # --- Estratégia 2: mirrors individuais do GitHub ---
    success = True
    for name, url in BRISQUE_GITHUB_MIRRORS.items():
        dest_path = needed[name]
        if dest_path.exists():
            print(f"  {name} já presente, pulando.")
            continue
        try:
            data = _download_bytes(url, name)
            _save(data, dest_path)
        except Exception as e:
            print(f"  ✗ Mirror falhou para {name}: {e}")
            success = False

    return success


# ---------------------------------------------------------------------------
# Download NIQE
# ---------------------------------------------------------------------------

def download_niqe(models_dir: Path) -> bool:
    dest = models_dir / NIQE_DEST_NAME
    if dest.exists():
        print(f"\n[NIQE] {NIQE_DEST_NAME} já presente, pulando.")
        return True

    print("\n[NIQE]")
    try:
        data = _download_bytes(NIQE_MAT_URL, NIQE_DEST_NAME)
        _save(data, dest)
        return True
    except Exception as e:
        print(f"  ✗ Falha: {e}")
        return False


# ---------------------------------------------------------------------------
# Verificação pós-download
# ---------------------------------------------------------------------------

def verify_models(models_dir: Path) -> None:
    print("\n[Verificação]")
    expected = ["allmodel", "allrange", NIQE_DEST_NAME]
    all_ok = True
    for name in expected:
        path = models_dir / name
        if path.exists():
            kb = path.stat().st_size / 1024
            print(f"  ✓ {name} ({kb:.1f} KB)")
        else:
            print(f"  ✗ {name} — NÃO ENCONTRADO")
            all_ok = False

    if all_ok:
        print("\nTodos os modelos prontos. Uso no código:")
        print(f"""
  from trueframe.pipeline.input_assessment import assess_input
  from PIL import Image

  img = Image.open("foto.jpg")
  result = assess_input(
      img,
      brisque_model_path="{models_dir / 'allmodel'}",
      brisque_range_path="{models_dir / 'allrange'}",
      niqe_model_path="{models_dir / NIQE_DEST_NAME}",
  )
""")
    else:
        print("\n⚠ Alguns modelos estão faltando. Veja os erros acima.")
        print("  Você pode baixar manualmente em:")
        print(f"    BRISQUE: {BRISQUE_ZIP_URL}")
        print(f"    NIQE:    {NIQE_MAT_URL}")
        print(f"  E colocar allmodel, allrange e {NIQE_DEST_NAME} em: {models_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Baixa os modelos pré-treinados do TrueFrame."
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help=f"Diretório de destino dos modelos (default: {DEFAULT_MODELS_DIR})",
    )
    parser.add_argument(
        "--brisque-only", action="store_true",
        help="Baixa apenas o BRISQUE"
    )
    parser.add_argument(
        "--niqe-only", action="store_true",
        help="Baixa apenas o NIQE"
    )
    args = parser.parse_args()

    models_dir: Path = args.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    print(f"Diretório de modelos: {models_dir}\n")

    ok = True

    if not args.niqe_only:
        ok &= download_brisque(models_dir)

    if not args.brisque_only:
        ok &= download_niqe(models_dir)

    verify_models(models_dir)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()