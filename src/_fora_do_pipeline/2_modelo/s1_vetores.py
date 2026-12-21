# Etapa 2 do pipeline (log do projeto, 26 e 27/10/2026), parte 1: o USFM congelado transforma
# cada recorte num vetor de 768 numeros -- a entrada da MLP e das caixas-brancas (s2).
#
#   rede      USFM (ViT-B/16) com os pesos do pre-treino, sem nenhum ajuste; como nada e treinado,
#             cada imagem passa uma unica vez e os vetores servem para as 10 divisoes e todos os modelos
#   vetor     media dos patches (use_mean_pooling=True, a configuracao do proprio USFM), decisao de
#             27/10/2026 -- o fc_norm nao vem no checkpoint e fica com a inicializacao padrao da
#             LayerNorm (peso 1, vies 0), igual nas duas bases
#   entrada   recorte do m2 (MedSAM, margem de 30%, percentis 1 e 99), 224x224 bicubica, normalizacao
#             do ImageNet (a do pre-treino do USFM), crop_pct = 1: so redimensiona, sem cortar borda
#   aumento   nenhum (o USFM nao e treinado)
#
# Rodar no Windows com GPU (roda em CPU, mais devagar). Saida:
# data/processed/2_modelo/vetores_usfm.npz (id_imagem e vetores, uma linha por imagem).

import os
import sys
from functools import partial
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image

IMAGENS = "data/interim/4_preparacao/imagens.csv"
SAIDA = "data/processed/2_modelo/vetores_usfm.npz"
USFM_PESOS = "models/usfm/USFM_latest.pth"
FONTES = ["thyroidxl", "tn5000"]
LOTE = 64

dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
usar_amp = dispositivo == "cuda"
os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
print("Dispositivo:", dispositivo)

imagens = pd.read_csv(IMAGENS, low_memory=False)
imagens = imagens[imagens["fonte"].isin(FONTES)].reset_index(drop=True)
print("Recortes:", len(imagens), "imagens de", imagens["id_nodulo"].nunique(), "nodulos")

# ---------- pesos do USFM (mesma carga dos scripts anteriores) ----------
sys.path.append("third_party/USFM")
from usdsgen.modules.backbone.vision_transformer import VisionTransformer
pesos_usfm = torch.load(USFM_PESOS, map_location="cpu", weights_only=False)
for chave in ["model", "state_dict", "module"]:
    if isinstance(pesos_usfm, dict) and isinstance(pesos_usfm.get(chave), dict):
        pesos_usfm = pesos_usfm[chave]
limpos = {}
for chave, valor in pesos_usfm.items():
    for prefixo in ["module.", "encoder.", "backbone."]:
        if chave.startswith(prefixo):
            chave = chave[len(prefixo):]
    limpos[chave] = valor
# o pre-treino usa um vies de posicao relativo compartilhado, copiado para cada bloco
if "rel_pos_bias.relative_position_bias_table" in limpos:
    compartilhado = limpos.pop("rel_pos_bias.relative_position_bias_table")
    for i in range(12):
        limpos["blocks." + str(i) + ".attn.relative_position_bias_table"] = compartilhado.clone()
pesos_usfm = {chave: valor for chave, valor in limpos.items() if "relative_position_index" not in chave}
rede = VisionTransformer(img_size=224, patch_size=16, in_chans=3, num_classes=0, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True, drop_path_rate=0.0, init_values=0.1, use_abs_pos_emb=False, use_rel_pos_bias=True, use_shared_rel_pos_bias=False, use_mean_pooling=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))
carga = rede.load_state_dict(pesos_usfm, strict=False)
assert all(chave.startswith("fc_norm") or "relative_position_index" in chave for chave in carga.missing_keys), carga.missing_keys
rede = rede.to(dispositivo).eval()
configuracao = {"input_size": (3, 224, 224), "interpolation": "bicubic", "mean": timm.data.IMAGENET_DEFAULT_MEAN, "std": timm.data.IMAGENET_DEFAULT_STD, "crop_pct": 1.0}
entrada_modelo = timm.data.create_transform(**configuracao)

# ---------- vetores ----------
partes = []
for inicio in range(0, len(imagens), LOTE):
    lote = imagens["recorte"].iloc[inicio:inicio + LOTE]
    x = torch.stack([entrada_modelo(Image.open(caminho).convert("RGB")) for caminho in lote]).to(dispositivo)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=usar_amp):
        partes.append(rede(x).float().cpu().numpy())
    if (inicio // LOTE) % 50 == 0:
        print("imagens processadas:", inicio + len(lote), "de", len(imagens))
vetores = np.concatenate(partes)

np.savez_compressed(SAIDA, id_imagem=imagens["id_imagem"].values.astype(str), vetores=vetores)
print("Vetores:", vetores.shape, "| media", round(float(vetores.mean()), 4), "| desvio", round(float(vetores.std()), 4), "| vetores com NaN:", int(np.isnan(vetores).any(axis=1).sum()))
print("Vetores calculados para", len(vetores), "imagens.")
print("Salvo em:", SAIDA)
