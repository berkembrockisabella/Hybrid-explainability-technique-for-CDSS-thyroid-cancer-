# Etapa 7 do protocolo v7: linhas de base, na mesma validacao cruzada (5 dobras do treino
# da STN), na mesma metrica (F1 macro por nodulo) e com os mesmos recortes do modelo
# principal. O F1 da melhor linha de base de cada caracteristica e a referencia da regra
# de aceitacao (etapa 9.6).
#
#   classe_mais_comum   DummyClassifier(strategy="most_frequent") -- o piso
#   congelado_<nome>    backbone sem treino gera um vetor por recorte (media das imagens
#                       do nodulo) + uma LogisticRegression por caracteristica, com
#                       class_weight="balanced" (a metrica e F1 macro; assim a linha de
#                       base fica mais forte e a comparacao, mais exigente)
#   regra_forma         so forma: razao altura/largura da mascara do MedSAM > 1 (media das
#                       imagens do nodulo) -> mais alta que larga; sem treino
#
# Entrada de cada backbone (etapa 6.5): transform do timm com a entrada e a normalizacao
# do pre-treino do backbone, crop_pct = 1 (recorte quadrado: so redimensiona, sem cortar
# borda), uma unica reamostragem. USFM: 224, bicubica, normalizacao do ImageNet.
# IC de 95% do F1 por scipy.stats.bootstrap (reamostra nodulos).
#
# Rodar no Windows (GPU opcional, so inferencia). Saidas em data/processed/5_extratores/:
# vetores/<backbone>.npz (um vetor por nodulo do treino da STN), linhas_de_base.csv e
# melhores_linhas_de_base.csv.

import os
import sys
from functools import partial
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from scipy.stats import bootstrap
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ENTRADA = "data/interim/4_preparacao/imagens.csv"
SAIDA = "data/processed/5_extratores"
USFM_PESOS = "models/usfm/USFM_latest.pth"
BACKBONES = ["densenet121.tv_in1k", "inception_v3.tv_in1k", "mobilenetv2_100.ra_in1k", "efficientnet_b3.ra2_in1k", "usfm"]
CARACTERISTICAS = ["composition", "echogenicity", "shape", "margin", "foci_macro", "foci_rim", "foci_punctate"]
LOTE = 32
N_BOOTSTRAP = 1000

os.makedirs(os.path.join(SAIDA, "vetores"), exist_ok=True)
dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
print("Dispositivo:", dispositivo)

# ---------- treino da STN, por nodulo ----------
imagens = pd.read_csv(ENTRADA, low_memory=False)
imagens = imagens[(imagens["fonte"] == "stn") & (imagens["divisao"] == "treino")].reset_index(drop=True)
nodulos = imagens.groupby("id_nodulo").agg(dobra=("dobra", "first"), razao=("razao_altura_largura", "mean"), **{c: (c, "first") for c in CARACTERISTICAS}).reset_index()
print("Treino da STN:", len(imagens), "imagens,", len(nodulos), "nodulos, dobras", sorted(nodulos["dobra"].unique()))

# ---------- vetores de cada backbone congelado ----------
vetores = {}
for nome in BACKBONES:
    caminho_vetores = os.path.join(SAIDA, "vetores", nome + ".npz")
    if os.path.exists(caminho_vetores):
        salvo = np.load(caminho_vetores, allow_pickle=True)
        vetores[nome] = pd.DataFrame(salvo["vetores"], index=salvo["id_nodulo"]).loc[nodulos["id_nodulo"]].values
        print(nome, ": vetores ja calculados")
        continue
    if nome == "usfm":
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
        configuracao = {"input_size": (3, 224, 224), "interpolation": "bicubic", "mean": timm.data.IMAGENET_DEFAULT_MEAN, "std": timm.data.IMAGENET_DEFAULT_STD}
    else:
        rede = timm.create_model(nome, pretrained=True, num_classes=0)
        configuracao = timm.data.resolve_data_config(model=rede)
    configuracao["crop_pct"] = 1.0
    transformacao = timm.data.create_transform(**configuracao)
    print(nome, ": entrada", configuracao["input_size"], configuracao["interpolation"], "| media", tuple(round(m, 3) for m in configuracao["mean"]))
    rede = rede.to(dispositivo).eval()

    partes = []
    for inicio in range(0, len(imagens), LOTE):
        # o recorte e cinza; convert("RGB") repete o cinza nos 3 canais
        lote = torch.stack([transformacao(Image.open(caminho).convert("RGB")) for caminho in imagens["recorte"].values[inicio:inicio + LOTE]]).to(dispositivo)
        with torch.no_grad():
            partes.append(rede(lote).float().cpu().numpy())
    por_imagem = pd.DataFrame(np.concatenate(partes))
    por_imagem["id_nodulo"] = imagens["id_nodulo"].values
    por_nodulo = por_imagem.groupby("id_nodulo").mean().loc[nodulos["id_nodulo"]]
    np.savez_compressed(caminho_vetores, vetores=por_nodulo.values, id_nodulo=por_nodulo.index.values)
    vetores[nome] = por_nodulo.values
    del rede
    if dispositivo == "cuda":
        torch.cuda.empty_cache()

# ---------- previsoes fora da dobra ----------
linhas = []
for caracteristica in CARACTERISTICAS:
    com_rotulo = nodulos[caracteristica].notna().values
    verdade = nodulos.loc[com_rotulo, caracteristica].astype(int).values
    dobras = nodulos.loc[com_rotulo, "dobra"].values
    previsoes = {}

    candidatos = {"classe_mais_comum": (DummyClassifier(strategy="most_frequent"), np.zeros((com_rotulo.sum(), 1)))}
    for nome in BACKBONES:
        candidatos["congelado_" + nome] = (make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")), vetores[nome][com_rotulo])
    for linha_de_base, (classificador, x) in candidatos.items():
        previsto = np.zeros(len(verdade), dtype=int)
        for dobra in np.unique(dobras):
            treino, teste = dobras != dobra, dobras == dobra
            previsto[teste] = classificador.fit(x[treino], verdade[treino]).predict(x[teste])
        previsoes[linha_de_base] = previsto
    if caracteristica == "shape":
        previsoes["regra_forma"] = np.where(nodulos.loc[com_rotulo, "razao"].values > 1, 3, 0)

    for linha_de_base, previsto in previsoes.items():
        f1 = f1_score(verdade, previsto, average="macro", zero_division=0)
        ic = bootstrap((verdade, previsto), lambda v, p: f1_score(v, p, average="macro", zero_division=0), paired=True, vectorized=False, n_resamples=N_BOOTSTRAP, method="percentile", random_state=42).confidence_interval
        linhas.append({"caracteristica": caracteristica, "linha_de_base": linha_de_base, "nodulos": len(verdade), "f1": f1, "ic_inferior": ic.low, "ic_superior": ic.high})
    print(caracteristica, ": linhas de base avaliadas em", len(verdade), "nodulos")

resultado = pd.DataFrame(linhas)
resultado.to_csv(os.path.join(SAIDA, "linhas_de_base.csv"), index=False)
melhores = resultado.loc[resultado.groupby("caracteristica")["f1"].idxmax()].set_index("caracteristica").loc[CARACTERISTICAS].reset_index()
caminho = os.path.join(SAIDA, "melhores_linhas_de_base.csv").replace("\\", "/")
melhores.to_csv(caminho, index=False)

pd.set_option("display.width", 220)
resultado["f1 [ic]"] = resultado["f1"].round(2).astype(str) + " [" + resultado["ic_inferior"].round(2).astype(str) + "; " + resultado["ic_superior"].round(2).astype(str) + "]"
print(resultado.pivot_table(index="linha_de_base", columns="caracteristica", values="f1 [ic]", aggfunc="first")[CARACTERISTICAS])
print("Melhor linha de base por caracteristica (referencia da etapa 9.6):")
print(melhores[["caracteristica", "linha_de_base", "f1", "ic_inferior", "ic_superior"]].round(3))
print("Linhas de base calculadas para", len(CARACTERISTICAS), "caracteristicas.")
print("Salvo em:", caminho)
