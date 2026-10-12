# Baixa o ThyroidXL do HuggingFace e copia os arquivos originais para data/raw/thyroidxl
#
# ATENCAO: rodar no Windows (terminal normal, na raiz do repositorio), nao no Claude --
# o HuggingFace esta bloqueado nos ambientes do Claude.
# A base e "gated": antes de rodar, aceitar os termos em
# https://huggingface.co/datasets/VNPT-AI/ThyroidXL e fazer huggingface-cli login.
#
# Versao 2: nao usa mais load_dataset -- ele tratava as pastas images/ e masks/ como
# classes, misturava imagens com mascaras e descartava os nomes dos arquivos e a tabela
# de pacientes (stats/id2info_eng.json). Agora a copia e dos arquivos originais.

import os
import time
import shutil
from huggingface_hub import snapshot_download

PASTA_SAIDA = "data/raw/thyroidxl"
# poucos downloads em paralelo -- com muitos, o HuggingFace responde 429 (Too Many Requests)
TRABALHADORES = 2
ESPERA_SEGUNDOS = 300
TENTATIVAS = 30

# etapa 1: baixa para o cache do HuggingFace, retomando de onde parou
pasta_hf = ""
for tentativa in range(1, TENTATIVAS + 1):
    try:
        pasta_hf = snapshot_download(repo_id="VNPT-AI/ThyroidXL", repo_type="dataset", max_workers=TRABALHADORES)
        print("Download completo.")
        break
    except Exception as erro:
        print("Tentativa", tentativa, "interrompida:", type(erro).__name__, str(erro)[:200])
        print("Esperando", ESPERA_SEGUNDOS, "s antes de retomar...")
        time.sleep(ESPERA_SEGUNDOS)

assert pasta_hf != "", "download nao terminou -- rodar o script de novo mais tarde"
print("Copia local em:", pasta_hf)

# etapa 2: copia os originais (images, masks, labels, stats/id2info_eng.json, splits)
# para dentro do repositorio, para os scripts nao dependerem do cache
shutil.copytree(pasta_hf, PASTA_SAIDA, dirs_exist_ok=True)

for split in ["train", "test"]:
    for pasta in ["images", "masks", "labels"]:
        caminho = os.path.join(PASTA_SAIDA, split, pasta)
        print(split, pasta, len(os.listdir(caminho)) if os.path.exists(caminho) else 0, "arquivos")
print("Salvo em:", PASTA_SAIDA)
