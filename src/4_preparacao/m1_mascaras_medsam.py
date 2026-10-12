# Etapa 6 do protocolo v7, partes 6.1 e 6.2: mascara do nodulo pelo MedSAM em todas as
# bases e bbox nova calculada a partir dela.
#
# Por que o MedSAM em todas as bases: cada base tem mascara e bbox feitas de um jeito, e no
# ThyroidXL o estilo da anotacao carrega o diagnostico (solidez da mascara anotada com AUC
# 0,98; fracao da bbox ocupada pela mascara com AUC 0,22). Com o mesmo processo em todas,
# o enquadramento do recorte (script m2) deixa de depender de quem anotou. A bbox anotada
# so serve de entrada para o MedSAM; as mascaras anotadas so servem para o Dice.
#
# Inferencia como no MedSAM_Inference.py oficial (imagem em 3 canais, 1024x1024, [0, 1];
# bbox na mesma escala; sigmoide, limiar 0,5), aplicada a uma regiao de contexto em volta
# da bbox anotada (MARGEM_CONTEXTO de cada lado) para o nodulo nao ficar pequeno demais
# nas imagens grandes. Depois: so o que esta dentro da bbox (folga de 5%), maior regiao,
# buracos preenchidos. Mascara vazia: fica a bbox anotada, marcada em bbox_origem.
#
# Rodar no Windows com GPU (pip install segment-anything; checkpoint em
# models/medsam/medsam_vit_b.pth). Retoma de onde parou (mascara ja gravada nao e refeita).
#
# Entrada: data/interim/3_divisao/imagens.csv. Saidas em data/interim/4_preparacao/:
# mascaras/<fonte>/<id_imagem>.png (mascara no tamanho da imagem original), mascaras.csv
# (tabela de entrada com a bbox nova) e dice.csv.

import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from segment_anything import sam_model_registry

ENTRADA = "data/interim/3_divisao/imagens.csv"
PASTA = "data/interim/4_preparacao/mascaras"
SAIDA = "data/interim/4_preparacao/mascaras.csv"
SAIDA_DICE = "data/interim/4_preparacao/dice.csv"
CHECKPOINT = "models/medsam/medsam_vit_b.pth"
MARGEM_CONTEXTO = 0.5

dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
print("Dispositivo:", dispositivo)
# o checkpoint foi salvo em GPU -- carregado com map_location para funcionar sem CUDA
modelo = sam_model_registry["vit_b"](checkpoint=None)
modelo.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
modelo = modelo.to(dispositivo).eval()

imagens = pd.read_csv(ENTRADA, low_memory=False)
linhas = []
for _, row in imagens.iterrows():
    caminho_mascara = os.path.join(PASTA, row["fonte"], row["id_imagem"] + ".png").replace("\\", "/")
    cinza = np.array(Image.open(row["imagem"]).convert("L"))
    altura, largura = cinza.shape
    if not os.path.exists(caminho_mascara):
        # regiao de contexto: quadrado em volta da bbox anotada, cortado no limite da imagem
        lado = max(row["xmax"] - row["xmin"], row["ymax"] - row["ymin"]) * (1 + 2 * MARGEM_CONTEXTO)
        cx, cy = (row["xmin"] + row["xmax"]) / 2, (row["ymin"] + row["ymax"]) / 2
        x0, y0 = max(0, int(cx - lado / 2)), max(0, int(cy - lado / 2))
        x1, y1 = min(largura, int(np.ceil(cx + lado / 2))), min(altura, int(np.ceil(cy + lado / 2)))
        regiao = cinza[y0:y1, x0:x1]
        entrada = np.array(Image.fromarray(regiao).resize((1024, 1024), Image.BICUBIC)).astype(np.float32)
        entrada = (entrada - entrada.min()) / max(entrada.max() - entrada.min(), 1e-8)
        tensor = torch.tensor(np.repeat(entrada[None, :, :], 3, axis=0))[None].to(dispositivo)
        caixa = np.array([(row["xmin"] - x0) / (x1 - x0), (row["ymin"] - y0) / (y1 - y0), (row["xmax"] - x0) / (x1 - x0), (row["ymax"] - y0) / (y1 - y0)]) * 1024
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dispositivo == "cuda"):
                embedding = modelo.image_encoder(tensor)
            esparso, denso = modelo.prompt_encoder(points=None, boxes=torch.tensor(caixa[None, None, :], dtype=torch.float, device=dispositivo), masks=None)
            logits, _ = modelo.mask_decoder(image_embeddings=embedding.float(), image_pe=modelo.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=esparso, dense_prompt_embeddings=denso, multimask_output=False)
            probabilidade = F.interpolate(torch.sigmoid(logits), size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False)
        mascara = np.zeros((altura, largura), dtype=bool)
        mascara[y0:y1, x0:x1] = probabilidade.squeeze().cpu().numpy() > 0.5
        # so dentro da bbox anotada (folga de 5%), maior regiao, sem buracos
        folga_x = 0.05 * (row["xmax"] - row["xmin"]) + 1
        folga_y = 0.05 * (row["ymax"] - row["ymin"]) + 1
        dentro = np.zeros(mascara.shape, dtype=bool)
        dentro[max(0, int(row["ymin"] - folga_y)):int(np.ceil(row["ymax"] + folga_y)), max(0, int(row["xmin"] - folga_x)):int(np.ceil(row["xmax"] + folga_x))] = True
        mascara = mascara & dentro
        componentes, n_regioes = ndimage.label(mascara)
        if n_regioes > 0:
            tamanhos = ndimage.sum(mascara, componentes, range(1, n_regioes + 1))
            mascara = ndimage.binary_fill_holes(componentes == (int(np.argmax(tamanhos)) + 1))
        os.makedirs(os.path.dirname(caminho_mascara), exist_ok=True)
        Image.fromarray((mascara * 255).astype(np.uint8)).save(caminho_mascara)
    else:
        mascara = np.array(Image.open(caminho_mascara)) > 127

    linha = row.to_dict()
    linha["mascara_medsam"] = caminho_mascara
    linha["area_medsam_px"] = int(mascara.sum())
    ys, xs = np.nonzero(mascara)
    if len(ys) > 0:
        # bbox nova pela mascara do MedSAM (6.2) e razao altura/largura (regra da forma, etapa 7)
        linha.update({"bbox_origem": "medsam", "bx0": xs.min(), "by0": ys.min(), "bx1": xs.max() + 1, "by1": ys.max() + 1})
        linha["razao_altura_largura"] = (ys.max() - ys.min() + 1) / (xs.max() - xs.min() + 1)
    else:
        linha.update({"bbox_origem": "anotada", "bx0": row["xmin"], "by0": row["ymin"], "bx1": row["xmax"], "by1": row["ymax"], "razao_altura_largura": np.nan})
    linha["dice"] = np.nan
    if isinstance(row["mascara_referencia"], str) and row["mascara_referencia"] != "":
        referencia = np.array(Image.open(row["mascara_referencia"]).convert("L")) > 127
        if referencia.shape == mascara.shape:
            linha["dice"] = 2 * (mascara & referencia).sum() / max(1, mascara.sum() + referencia.sum())
    linhas.append(linha)
    if len(linhas) % 1000 == 0:
        print(len(linhas), "de", len(imagens), "mascaras")

resultado = pd.DataFrame(linhas)
resultado.to_csv(SAIDA, index=False)

# Dice por base e, no ThyroidXL, por classe -- se o MedSAM errar mais nos malignos, isso
# tambem vira vies
resultado["grupo_dice"] = resultado["fonte"]
xl = resultado["fonte"] == "thyroidxl"
resultado.loc[xl, "grupo_dice"] = "thyroidxl_" + resultado.loc[xl, "mal"].map({0: "benigno", 1: "maligno"})
dice = resultado[resultado["dice"].notna()].groupby("grupo_dice")["dice"].agg(["size", "mean", "median", lambda s: int((s < 0.7).sum())])
dice.columns = ["n", "dice_medio", "dice_mediano", "abaixo_de_0_7"]
dice.to_csv(SAIDA_DICE)
print("Mascaras do MedSAM para", len(resultado), "imagens.")
print("Mascaras vazias (ficou a bbox anotada):", int((resultado["bbox_origem"] == "anotada").sum()), resultado.loc[resultado["bbox_origem"] == "anotada", "fonte"].value_counts().to_dict())
# bbox do MedSAM em relacao a anotada: valores muito baixos indicam mascara que pegou so
# parte do nodulo (o recorte do m2 ficaria pequeno demais) -- conferir antes de seguir
resultado["fracao_bbox"] = (resultado["bx1"] - resultado["bx0"]) * (resultado["by1"] - resultado["by0"]) / ((resultado["xmax"] - resultado["xmin"]) * (resultado["ymax"] - resultado["ymin"]))
print("Area da bbox do MedSAM / area da bbox anotada, por base:")
print(resultado.groupby("fonte")["fracao_bbox"].describe(percentiles=[0.01, 0.1, 0.5]).round(2))
print("Imagens com fracao abaixo de 0,25:", int((resultado["fracao_bbox"] < 0.25).sum()), resultado.loc[resultado["fracao_bbox"] < 0.25, "fonte"].value_counts().to_dict())
print("Dice contra a referencia:")
print(dice.round(3))
print("Salvo em:", SAIDA)
print("Salvo em:", SAIDA_DICE)
