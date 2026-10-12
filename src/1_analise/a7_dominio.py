# Etapa 3 do protocolo (secao 3.3): diferenca de dominio entre as bases por adversarial
# validation. O USFM congelado transforma cada recorte num vetor; uma regressao logistica
# tenta adivinhar de qual base vem cada nodulo, para cada par de bases. AUC perto de 0,5:
# bases parecidas (juntar no treino faz sentido); perto de 1: dominios diferentes (uma
# serve melhor como teste externo). Tambem mostra de qual candidata ThyroidXL e TN5000
# estao mais perto.
#
# Recorte so para esta medida (a preparacao definitiva e a etapa 6): quadrado na bbox com
# 30% de margem, intensidade pelos percentis 1 e 99 no recorte (MONAI), 224x224 com
# antialias, normalizacao do ImageNet (a mesma do pre-treino do USFM, conferida em
# third_party/USFM/usdsgen/data/datasets.py). Vetor do nodulo = media das suas imagens.
#
# Rodar no Windows com GPU, depois do a6. Saidas em data/interim/1_analise/comparacao/:
# vetores_usfm.npz (um vetor por nodulo) e dominio_auc.csv (uma linha por par de bases).

import os
import sys
import itertools
from functools import partial
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from monai.transforms import ScaleIntensityRangePercentiles
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ENTRADA = "data/interim/2_preprocessamento/imagens.csv"
DDTI_NODULOS = "data/interim/1_analise/comparacao/ddti_um_contorno.csv"
DDTI_INVENTARIO = "data/interim/1_analise/ddti/inventario.csv"
DDTI_CONTORNOS = "data/interim/1_analise/ddti/contornos.csv"
SAIDA = "data/interim/1_analise/comparacao"
USFM_PESOS = "models/usfm/USFM_latest.pth"
MARGEM = 0.3
TAMANHO = 224
LOTE = 64
BASES = ["stn", "stanford", "ddti", "thyroidxl", "tn5000"]

dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
print("Dispositivo:", dispositivo)

# ---------- imagens: formato comum + DDTI com um contorno ----------
dados = pd.read_csv(ENTRADA, low_memory=False)[["fonte", "id_nodulo", "grupo", "imagem", "xmin", "ymin", "xmax", "ymax"]]
ddti_nodulos = pd.read_csv(DDTI_NODULOS)
ddti_contornos = pd.read_csv(DDTI_CONTORNOS)
ddti_arquivos = pd.read_csv(DDTI_INVENTARIO)[["imagem", "arquivo"]]
ddti = ddti_contornos[("ddti_" + ddti_contornos["caso"].astype(str)).isin(ddti_nodulos["id_nodulo"])].merge(ddti_arquivos, on="imagem")
ddti = pd.DataFrame({"fonte": "ddti", "id_nodulo": "ddti_" + ddti["caso"].astype(str), "grupo": "ddti_" + ddti["caso"].astype(str), "imagem": ddti["arquivo"], "xmin": ddti["xmin"], "ymin": ddti["ymin"], "xmax": ddti["xmax"], "ymax": ddti["ymax"]})
imagens = pd.concat([dados, ddti], ignore_index=True)
print("Imagens por base:")
print(imagens["fonte"].value_counts())

# ---------- USFM congelado (mesma carga do x1_treinar.py) ----------
sys.path.append("third_party/USFM")
from usdsgen.modules.backbone.vision_transformer import VisionTransformer
pesos = torch.load(USFM_PESOS, map_location="cpu", weights_only=False)
for chave in ["model", "state_dict", "module"]:
    if isinstance(pesos, dict) and isinstance(pesos.get(chave), dict):
        pesos = pesos[chave]
limpos = {}
for chave, valor in pesos.items():
    for prefixo in ["module.", "encoder.", "backbone."]:
        if chave.startswith(prefixo):
            chave = chave[len(prefixo):]
    limpos[chave] = valor
# o pre-treino usa um vies de posicao relativo compartilhado, copiado para cada bloco
if "rel_pos_bias.relative_position_bias_table" in limpos:
    compartilhado = limpos.pop("rel_pos_bias.relative_position_bias_table")
    for i in range(12):
        limpos["blocks." + str(i) + ".attn.relative_position_bias_table"] = compartilhado.clone()
limpos = {chave: valor for chave, valor in limpos.items() if "relative_position_index" not in chave}
rede = VisionTransformer(img_size=224, patch_size=16, in_chans=3, num_classes=0, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True, drop_path_rate=0.0, init_values=0.1, use_abs_pos_emb=False, use_rel_pos_bias=True, use_shared_rel_pos_bias=False, use_mean_pooling=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))
carga = rede.load_state_dict(limpos, strict=False)
assert all(chave.startswith("fc_norm") or "relative_position_index" in chave for chave in carga.missing_keys), carga.missing_keys
rede = rede.to(dispositivo).eval()
media = torch.tensor([0.485, 0.456, 0.406], device=dispositivo).view(1, 3, 1, 1)
desvio = torch.tensor([0.229, 0.224, 0.225], device=dispositivo).view(1, 3, 1, 1)
percentis = ScaleIntensityRangePercentiles(lower=1, upper=99, b_min=0.0, b_max=1.0, clip=True)

# ---------- vetores por imagem ----------
vetores = []
for inicio in range(0, len(imagens), LOTE):
    lote = []
    for _, row in imagens.iloc[inicio:inicio + LOTE].iterrows():
        imagem = np.array(Image.open(row["imagem"]).convert("L"), dtype=np.float32)
        # quadrado centrado na bbox, completado com preto fora da imagem
        lado = max(row["xmax"] - row["xmin"], row["ymax"] - row["ymin"]) * (1 + 2 * MARGEM)
        cx, cy = (row["xmin"] + row["xmax"]) / 2, (row["ymin"] + row["ymax"]) / 2
        x0, y0 = int(round(cx - lado / 2)), int(round(cy - lado / 2))
        lado = int(round(lado))
        quadrado = np.zeros((lado, lado), dtype=np.float32)
        ax0, ay0 = max(x0, 0), max(y0, 0)
        ax1, ay1 = min(x0 + lado, imagem.shape[1]), min(y0 + lado, imagem.shape[0])
        quadrado[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = imagem[ay0:ay1, ax0:ax1]
        recorte = percentis(torch.from_numpy(quadrado)[None])
        lote.append(F.interpolate(recorte[None], size=(TAMANHO, TAMANHO), mode="bilinear", antialias=True, align_corners=False)[0])
    x = (torch.stack(lote).repeat(1, 3, 1, 1).to(dispositivo) - media) / desvio
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dispositivo == "cuda"):
        vetores.append(rede(x).float().cpu().numpy())
    if (inicio // LOTE) % 50 == 0:
        print("imagens processadas:", inicio + len(lote), "de", len(imagens))
vetores = np.concatenate(vetores)

# vetor do nodulo = media das suas imagens
tabela = pd.DataFrame(vetores)
tabela["id_nodulo"] = imagens["id_nodulo"].values
por_nodulo = tabela.groupby("id_nodulo").mean()
nodulos = imagens.drop_duplicates("id_nodulo").set_index("id_nodulo").loc[por_nodulo.index, ["fonte", "grupo"]]
np.savez_compressed(os.path.join(SAIDA, "vetores_usfm.npz"), vetores=por_nodulo.values, id_nodulo=por_nodulo.index.values, fonte=nodulos["fonte"].values, grupo=nodulos["grupo"].values)

# ---------- adversarial validation por par de bases ----------
linhas = []
for base_a, base_b in itertools.combinations(BASES, 2):
    par = (nodulos["fonte"] == base_a) | (nodulos["fonte"] == base_b)
    x = por_nodulo.values[par.values]
    y = (nodulos["fonte"].values[par.values] == base_b).astype(int)
    grupos = nodulos["grupo"].values[par.values]
    classificador = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    # validacao cruzada por grupo de paciente: o mesmo paciente nunca no treino e no teste
    aucs = cross_val_score(classificador, x, y, groups=grupos, cv=StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42), scoring="roc_auc")
    linhas.append({"base_a": base_a, "base_b": base_b, "nodulos_a": int((y == 0).sum()), "nodulos_b": int((y == 1).sum()), "auc": aucs.mean(), "dp_dobras": aucs.std()})
    print(base_a, "x", base_b, "| AUC", round(aucs.mean(), 3), "+-", round(aucs.std(), 3))

resultado = pd.DataFrame(linhas)
caminho = os.path.join(SAIDA, "dominio_auc.csv").replace("\\", "/")
resultado.to_csv(caminho, index=False)
print(resultado.pivot_table(index="base_a", columns="base_b", values="auc").round(2))
print("Dominio medido para", len(resultado), "pares de bases e", len(por_nodulo), "nodulos.")
print("Salvo em:", caminho)
