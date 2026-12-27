# trueframe/pipeline/exif_analysis.py
#
# Exchangeable image file format Analysis (EXIF)
# ---------------------------------------------------------------------------
# Analyse exif metadata and verify inconsotensies, adding score with the level of suspistion the image brings
# 
#
# Layers:
#   1. Presence and completeness
#   2. Internal physical consistency
#   3. Software pipeline and proceniency
# Output contract (Ensemble Layer):
#   {
#     'module':          'dct',
#     'enabled':         bool,
#     'score':           float,   # 0.0 = real, 1.0 = synthetic
#     'confidence':      float,
#     'ensemble_weight': float,
#     'features':        dict,
#     'visualizations':  dict,
#     'warnings':        list[str],
#   }


import subprocess
import json
import os
import shutil

# Como tiramos o -g1, agora buscamos as tags diretas em vez dos grupos de diretórios.
# Você pode adicionar as tags que achar mais úteis aqui.
BASIC_TAGS = [
    "FileName", 
    "FileType", 
    "ImageSize", 
    "Make", 
    "Model", 
    "Software", 
    "CreateDate"
]

def is_running_in_docker():
    return os.path.exists('/.dockerenv') or os.environ.get('RUNNING_IN_DOCKER') == 'true'

def exiftool_available() -> bool:
    return shutil.which('exiftool') is not None

def get_metadata(image_path):
    """Extrai metadados de forma plana (flat) usando ExifTool."""
    try:
        # Removido o '-g1'. Mantido o '-j' (JSON), '-a' (Duplicados), '-u' (Desconhecidos)
        cmd = ['exiftool', '-j', '-a', '-u', image_path]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        
        # O ExifTool retorna uma lista de dicionários (um por arquivo lido). 
        # Como passamos 1 arquivo, pegamos o índice [0].
        return json.loads(result.stdout)[0]
    except subprocess.CalledProcessError as e:
        print(f" [!] Erro de execução do ExifTool: {e}")
        return None
    except Exception as e:
        print(f" [!] Erro inesperado: {e}")
        return None

def get_basic_info(data):
    """Filtra o dicionário completo para retornar apenas as tags básicas."""
    if not data:
        return {}
    # Usa dictionary comprehension para pegar apenas as chaves de BASIC_TAGS que existem na imagem.
    # Sem asserts, então não quebra se faltar algum dado (ex: imagens geradas por IA).
    return {k: data[k] for k in BASIC_TAGS if k in data}

if __name__ == "__main__":
    if not exiftool_available():
        print("[!] ExifTool não encontrado no PATH.")
        exit(1)

    image_path = input("Image path: ").strip()
    
    if os.path.exists(image_path):
        data = get_metadata(image_path)
        basic_info = get_basic_info(data)
        
        print("\n--- Informações Básicas ---")
        for key, value in basic_info.items():
            print(f"{key}: {value}")
    else:
        print("[!] Arquivo não encontrado.")