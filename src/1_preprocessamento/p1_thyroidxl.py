# Etapa 1 (pre-processamento): ThyroidXL no formato comum -- uma linha por imagem, imagem em
# tons de cinza e a bbox que serve de entrada para o MedSAM (m1).
#
#   rotulo   campo conclusion da tabela de pacientes (id2info): 1 e 2 maligno, 3 e 4 benigno.
#            O labels_orig nunca e lido -- traz o diagnostico escrito no campo label
#   nodulo   um por paciente (o artigo diz um nodulo por imagem, o mais suspeito), entao o
#            paciente e o nodulo e o grupo da divisao (d1)
#   nivel TR campo TIRADS do nodule_1 -- fato do nodulo no conhecimento de fundo (etapa 4)
#   bbox     tirada da mascara anotada (maior regiao); serve so de entrada do MedSAM
#
# Saidas: data/interim/2_preprocessamento/thyroidxl/imagens/*.png e
# data/interim/2_preprocessamento/thyroidxl.csv. Retoma de onde parou: imagem ja gravada nao e refeita.

import os
import json
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

PASTA = "data/raw/thyroidxl"
SAIDA = "data/interim/2_preprocessamento/thyroidxl"
MAPA_MALIGNIDADE = {1: 1, 2: 1, 3: 0, 4: 0}

os.makedirs(os.path.join(SAIDA, "imagens"), exist_ok=True)
info = json.load(open(os.path.join(PASTA, "stats/id2info_eng.json"), encoding="utf-8"))
pacientes_split = {}
for split in ["train", "test"]:
    for paciente in open(os.path.join(PASTA, "stats", split + "_patients.txt")).read().split():
        pacientes_split[paciente] = split

linhas = []
for paciente, dados in info.items():
    split = pacientes_split[paciente]
    nodulo = dados["nodule_1"] or {}
    for nome_imagem in dados["images"]:
        id_imagem = "thyroidxl_" + nome_imagem.replace(".png", "")
        caminho_imagem = os.path.join(SAIDA, "imagens", id_imagem + ".png").replace("\\", "/")
        if not os.path.exists(caminho_imagem):
            Image.open(os.path.join(PASTA, split, "images", nome_imagem)).convert("L").save(caminho_imagem)
        # bbox da maior regiao da mascara anotada -- a mascara em si nao entra em nenhuma medida
        mascara = np.array(Image.open(os.path.join(PASTA, split, "masks", nome_imagem)).convert("L")) > 127
        componentes, n_regioes = ndimage.label(mascara)
        if n_regioes > 1:
            tamanhos = ndimage.sum(mascara, componentes, range(1, n_regioes + 1))
            mascara = componentes == (int(np.argmax(tamanhos)) + 1)
        ys, xs = np.nonzero(mascara)
        linhas.append({
            "fonte": "thyroidxl",
            "id_imagem": id_imagem,
            "id_nodulo": "thyroidxl_" + paciente,
            "grupo": "thyroidxl_" + paciente,
            "imagem": caminho_imagem,
            "mal": MAPA_MALIGNIDADE.get(dados["conclusion"], np.nan),
            "tirads_informado": nodulo.get("TIRADS"),
            "xmin": int(xs.min()) if len(xs) > 0 else np.nan,
            "ymin": int(ys.min()) if len(ys) > 0 else np.nan,
            "xmax": int(xs.max()) if len(xs) > 0 else np.nan,
            "ymax": int(ys.max()) if len(ys) > 0 else np.nan,
        })
        if len(linhas) % 2000 == 0:
            print(len(linhas), "imagens processadas")

resultado = pd.DataFrame(linhas)
resultado.to_csv(SAIDA + ".csv", index=False)
print("ThyroidXL pre-processado:", len(resultado), "imagens de", resultado["id_nodulo"].nunique(), "nodulos.")
print("Malignos (nodulos):", int(resultado.drop_duplicates("id_nodulo")["mal"].sum()))
print("Sem rotulo:", int(resultado["mal"].isna().sum()), "| sem bbox:", int(resultado["xmin"].isna().sum()), "| sem nivel TR:", int(resultado.drop_duplicates("id_nodulo")["tirads_informado"].isna().sum()))
print("Salvo em:", SAIDA + ".csv")
