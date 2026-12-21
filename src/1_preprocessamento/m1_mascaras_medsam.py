# Etapa 1 (pre-processamento): mascara do nodulo pelo MedSAM nas duas bases e bbox nova
# calculada a partir dela.
#
# Por que o MedSAM nas duas bases: cada base tem bbox feita de um jeito, e no ThyroidXL o estilo
# da anotacao carrega o diagnostico (solidez da mascara anotada com AUC 0,98). Com o mesmo
# processo nas duas, o enquadramento do recorte (m2) deixa de depender de quem anotou. A bbox
# anotada so serve de entrada para o MedSAM.
#
# Inferencia como no MedSAM_Inference.py oficial (imagem em 3 canais, 1024x1024, [0, 1]; bbox na
# mesma escala; sigmoide, limiar 0,5), aplicada a uma regiao de contexto em volta da bbox
# anotada (MARGEM_CONTEXTO de cada lado) para o nodulo nao ficar pequeno demais nas imagens
# grandes. Depois: so o que esta dentro da bbox (folga de 5%), maior regiao, buracos preenchidos.
#
# GPU recomendada (pip install segment-anything; checkpoint em models/medsam/medsam_vit_b.pth).
# Retoma de onde parou: mascara ja gravada nao e refeita.
#
# Entrada: data/interim/2_preprocessamento/imagens.csv (p6). Saidas em data/interim/4_preparacao/:
# mascaras/<fonte>/<id_imagem>.png (mascara no tamanho da imagem original) e mascaras.csv
# (tabela de entrada com a bbox nova).

import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from segment_anything import sam_model_registry

ENTRADA = "data/interim/2_preprocessamento/imagens.csv"
PASTA = "data/interim/4_preparacao/mascaras"
SAIDA = "data/interim/4_preparacao/mascaras.csv"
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
    ys, xs = np.nonzero(mascara)
    if len(ys) > 0:
        # bbox nova pela mascara do MedSAM -- e ela que centra o recorte do m2
        linha.update({"bbox_origem": "medsam", "bx0": xs.min(), "by0": ys.min(), "bx1": xs.max() + 1, "by1": ys.max() + 1})
    else:
        # mascara vazia: fica a bbox anotada (valor neutro em vez de descartar a imagem)
        linha.update({"bbox_origem": "anotada", "bx0": row["xmin"], "by0": row["ymin"], "bx1": row["xmax"], "by1": row["ymax"]})
    linhas.append(linha)
    if len(linhas) % 1000 == 0:
        print(len(linhas), "de", len(imagens), "mascaras")

resultado = pd.DataFrame(linhas)
resultado.to_csv(SAIDA, index=False)
print("Mascaras do MedSAM para", len(resultado), "imagens.")
print("Mascaras vazias (ficou a bbox anotada):", int((resultado["bbox_origem"] == "anotada").sum()))
print("Salvo em:", SAIDA)
