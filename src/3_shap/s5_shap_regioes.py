# Etapa 3 do pipeline, parte 2: SHAP por regiao -- onde a rede olhou para decidir -- e o quanto essa
# explicacao e fiel a rede. Modelo explicado: USFM com ajuste fino parcial + MLP (s3_ajuste_fino.py), uma rede
# por divisao.
#
#   jogadores   as tres regioes do s4_regioes.py: interior, borda e entorno
#   coalizoes   as 8 versoes do recorte (cada regiao mantida ou apagada); regiao apagada recebe a media
#               de intensidade do proprio recorte -- um cinza neutro, sem borda nova desenhada
#   funcao      o logito da MLP: perto de 0 e 1 a probabilidade achata e esconde a contribuicao
#   Shapley     exato, sem sorteio: com 3 jogadores, o peso de cada coalizao sem o jogador e 1/3 (vazia),
#               1/6 (um outro) e 1/3 (os dois outros). Conferencia (eficiencia): soma dos tres valores =
#               logito completo - logito vazio
#   nodulo      media dos valores das suas imagens -- a mesma media de logitos que decide o nodulo no s3
#   fatos       ordem das regioes pelo valor absoluto (alta, media, baixa) -- diz onde a rede olhou, nao
#               para que lado decidiu: o sinal carregaria a propria predicao e tornaria a explicacao circular
#   onde        so os nodulos do ThyroidXL na validacao e no teste de cada divisao (inducao e fidelidade)
#   fidelidade  duas medidas por nodulo, com os logitos medios das 8 coalizoes (as mesmas do Shapley, mesma
#               referencia cinza) -- 1 = o SHAP ordena certo, 0 = errado, 0,5 = empate:
#                 remocao   apagar so a regiao rel_alta muda o logito mais do que apagar so a rel_baixa
#                 deletion  apagar as regioes na ordem do SHAP (rel_alta, depois rel_alta + rel_media) derruba o
#                           escore da classe decidida mais rapido do que na ordem inversa (Samek et al., 2017,
#                           adaptado a regioes); escore = logito - corte se a rede disse maligno, corte - logito
#                           se disse benigno; "mais rapido" = media dos dois passos menor
#               Limitacao: a imagem com regioes apagadas fica fora da distribuicao de treino da rede
#
# Retoma de onde parou: divisao ja gravada nao e refeita. Rodar no Windows com GPU. Antes: s3_ajuste_fino.py
# e s4_regioes.py. Saidas em data/processed/3_shap/: shap_<repeticao>.csv por divisao e shap_regioes.csv
# com todas juntas (uma linha por nodulo e divisao), e fidelidade_shap.csv (media por divisao e conjunto).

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
REGIOES = "data/processed/3_shap/regioes.csv"
DIVISOES = "data/processed/1_preprocessamento/divisoes.csv"
PASTA_PREVISOES = "data/processed/2_modelo/ajuste_fino"
PASTA_MODELOS = "models/2_modelo"
USFM_PESOS = "models/usfm/USFM_latest.pth"
PASTA_SAIDA = "data/processed/3_shap"
REPETICOES = list(range(10))
N_BLOCOS = 12
CAMADA_OCULTA = 128
NOMES_REGIOES = ["interior", "borda", "entorno"]
# valor de cada regiao na imagem de regioes do s4
CODIGOS = {"interior": 2, "borda": 1, "entorno": 0}
# coalizoes: tupla (interior, borda, entorno), 1 = regiao mantida
COALIZOES = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
# peso de Shapley de uma coalizao sem o jogador, pelo tamanho dela (n = 3)
PESO_SHAPLEY = {0: 1 / 3, 1: 1 / 6, 2: 1 / 3}
LOTE_IMAGENS = 8
NIVEIS = ["alta", "media", "baixa"]

dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
usar_amp = dispositivo == "cuda"
os.makedirs(PASTA_SAIDA, exist_ok=True)
print("Dispositivo:", dispositivo)

imagens = pd.read_csv(IMAGENS, low_memory=False)
imagens = imagens[imagens["fonte"] == "thyroidxl"][["id_imagem", "id_nodulo", "recorte"]]
imagens = imagens.merge(pd.read_csv(REGIOES)[["id_imagem", "regioes"]], on="id_imagem")
divisoes = pd.read_csv(DIVISOES)

# ---------- pesos do USFM original (mesma carga do s3); as partes ajustadas entram por divisao ----------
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
if "rel_pos_bias.relative_position_bias_table" in limpos:
    compartilhado = limpos.pop("rel_pos_bias.relative_position_bias_table")
    for i in range(N_BLOCOS):
        limpos["blocks." + str(i) + ".attn.relative_position_bias_table"] = compartilhado.clone()
pesos_usfm = {chave: valor for chave, valor in limpos.items() if "relative_position_index" not in chave}
configuracao = {"input_size": (3, 224, 224), "interpolation": "bicubic", "mean": timm.data.IMAGENET_DEFAULT_MEAN, "std": timm.data.IMAGENET_DEFAULT_STD, "crop_pct": 1.0}
entrada_modelo = timm.data.create_transform(**configuracao)

for repeticao in REPETICOES:
    caminho_divisao = os.path.join(PASTA_SAIDA, "shap_" + str(repeticao) + ".csv")
    if os.path.exists(caminho_divisao):
        print("Ja feita: divisao", repeticao)
        continue
    conjunto = divisoes[divisoes["repeticao"] == repeticao].set_index("id_nodulo")["conjunto"]
    dados = imagens.copy()
    dados["conjunto"] = dados["id_nodulo"].map(conjunto)
    dados = dados[dados["conjunto"].isin(["validacao", "teste"])].reset_index(drop=True)

    # ---------- rede da divisao: USFM original + blocos finais, fc_norm e cabeca ajustados ----------
    rede = VisionTransformer(img_size=224, patch_size=16, in_chans=3, num_classes=0, embed_dim=768, depth=N_BLOCOS, num_heads=12, mlp_ratio=4, qkv_bias=True, drop_path_rate=0.1, init_values=0.1, use_abs_pos_emb=False, use_rel_pos_bias=True, use_shared_rel_pos_bias=False, use_mean_pooling=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))
    rede.load_state_dict(pesos_usfm, strict=False)
    cabeca = nn.Sequential(nn.Linear(rede.num_features, CAMADA_OCULTA), nn.ReLU(), nn.Linear(CAMADA_OCULTA, 1))
    modelo = nn.ModuleDict({"backbone": rede, "cabeca": cabeca})
    ajustadas = torch.load(os.path.join(PASTA_MODELOS, "ajuste_fino_" + str(repeticao) + ".pt"), map_location="cpu")
    carga = modelo.load_state_dict({chave: valor.float() for chave, valor in ajustadas.items()}, strict=False)
    assert len(carga.unexpected_keys) == 0, carga.unexpected_keys
    assert not any(chave.startswith("cabeca.") or chave.startswith("backbone.fc_norm.") for chave in carga.missing_keys), "parte ajustada sem peso"
    modelo = modelo.to(dispositivo).eval()
    print("===== divisao", repeticao, "| imagens:", len(dados), "| nodulos:", dados["id_nodulo"].nunique())

    # ---------- logito das 8 coalizoes de cada imagem ----------
    linhas_imagem = []
    for inicio in range(0, len(dados), LOTE_IMAGENS):
        lote = dados.iloc[inicio:inicio + LOTE_IMAGENS]
        versoes = []
        for _, row in lote.iterrows():
            recorte = np.array(Image.open(row["recorte"]).convert("RGB"), dtype=np.float32)
            regioes = np.array(Image.open(row["regioes"]))
            media = recorte.mean()
            for coalizao in COALIZOES:
                versao = recorte.copy()
                for mantida, regiao in zip(coalizao, NOMES_REGIOES):
                    if not mantida:
                        versao[regioes == CODIGOS[regiao]] = media
                versoes.append(entrada_modelo(Image.fromarray(versao.round().astype(np.uint8))))
        x = torch.stack(versoes).to(dispositivo)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=usar_amp):
            logitos = modelo["cabeca"](modelo["backbone"](x)).float().squeeze(1).cpu().numpy().reshape(len(lote), len(COALIZOES))
        for (_, row), valores in zip(lote.iterrows(), logitos):
            v = dict(zip(COALIZOES, valores))
            linha = {"id_nodulo": row["id_nodulo"], "conjunto": row["conjunto"], "logito_completo": v[(1, 1, 1)], "logito_vazio": v[(0, 0, 0)]}
            # logito de cada coalizao, para a fidelidade no nodulo (v_101 = interior e entorno mantidos)
            for coalizao in COALIZOES:
                linha["v_" + "".join(str(c) for c in coalizao)] = v[coalizao]
            for posicao, regiao in enumerate(NOMES_REGIOES):
                phi = 0.0
                for coalizao in COALIZOES:
                    if coalizao[posicao] == 1:
                        continue
                    com = list(coalizao)
                    com[posicao] = 1
                    phi += PESO_SHAPLEY[sum(coalizao)] * (v[tuple(com)] - v[coalizao])
                linha["shap_" + regiao] = phi
            linhas_imagem.append(linha)
        if inicio % 800 == 0:
            print(inicio, "de", len(dados), "imagens")

    por_imagem = pd.DataFrame(linhas_imagem)
    erro = (por_imagem[["shap_" + r for r in NOMES_REGIOES]].sum(axis=1) - (por_imagem["logito_completo"] - por_imagem["logito_vazio"])).abs().max()
    assert erro < 1e-3, "a soma dos valores de Shapley nao fecha com o logito: " + str(erro)
    # nodulo: media das suas imagens; ordem das regioes pelo valor absoluto
    por_nodulo = por_imagem.groupby(["id_nodulo", "conjunto"], as_index=False).mean(numeric_only=True)
    ordem = np.argsort(-por_nodulo[["shap_" + r for r in NOMES_REGIOES]].abs().values, axis=1)
    for posicao, nivel in enumerate(NIVEIS):
        por_nodulo["regiao_" + nivel] = [NOMES_REGIOES[i] for i in ordem[:, posicao]]
    por_nodulo.insert(0, "repeticao", repeticao)

    # conferencia: o logito da imagem completa reproduz a previsao do s3 (mesma rede, nada apagado)
    s3 = pd.read_csv(os.path.join(PASTA_PREVISOES, str(repeticao) + "_previsoes_mlp.csv"))[["id_nodulo", "logito_mlp", "maligno_mlp", "corte"]]
    por_nodulo = por_nodulo.merge(s3, on="id_nodulo", how="left")
    diferenca = (por_nodulo["logito_completo"] - por_nodulo["logito_mlp"]).abs()
    print("divisao", repeticao, "| diferenca entre logito completo e s3 (deve ficar perto de 0): mediana", round(float(diferenca.median()), 4), "maxima", round(float(diferenca.max()), 4))

    # ---------- fidelidade do SHAP: remocao e deletion, com os logitos medios das coalizoes ----------
    fid_remocao, fid_deletion = [], []
    for _, row in por_nodulo.iterrows():
        alta, media, baixa = [NOMES_REGIOES.index(row["regiao_" + nivel]) for nivel in NIVEIS]
        sem = {}
        for apagadas in [(alta,), (baixa,), (alta, media), (baixa, media)]:
            coalizao = "".join("0" if i in apagadas else "1" for i in range(3))
            sem[apagadas] = row["v_" + coalizao]
        mudanca_alta = abs(row["logito_completo"] - sem[(alta,)])
        mudanca_baixa = abs(row["logito_completo"] - sem[(baixa,)])
        fid_remocao.append(1.0 if mudanca_alta > mudanca_baixa else (0.5 if mudanca_alta == mudanca_baixa else 0.0))
        sinal = 1 if row["maligno_mlp"] == 1 else -1
        area_shap = np.mean([sinal * (sem[(alta,)] - row["corte"]), sinal * (sem[(alta, media)] - row["corte"])])
        area_inversa = np.mean([sinal * (sem[(baixa,)] - row["corte"]), sinal * (sem[(baixa, media)] - row["corte"])])
        fid_deletion.append(1.0 if area_shap < area_inversa else (0.5 if area_shap == area_inversa else 0.0))
    por_nodulo["fid_remocao"] = fid_remocao
    por_nodulo["fid_deletion"] = fid_deletion
    print("divisao", repeticao, "| fidelidade do SHAP no teste: remocao", round(por_nodulo.loc[por_nodulo["conjunto"] == "teste", "fid_remocao"].mean(), 3), "deletion", round(por_nodulo.loc[por_nodulo["conjunto"] == "teste", "fid_deletion"].mean(), 3))
    por_nodulo.to_csv(caminho_divisao, index=False)
    print(por_nodulo["regiao_alta"].value_counts(normalize=True).round(3).to_dict())
    del modelo
    if dispositivo == "cuda":
        torch.cuda.empty_cache()

arquivos = [os.path.join(PASTA_SAIDA, "shap_" + str(r) + ".csv") for r in REPETICOES]
resultado = pd.concat([pd.read_csv(a) for a in arquivos if os.path.exists(a)], ignore_index=True)
caminho = os.path.join(PASTA_SAIDA, "shap_regioes.csv")
resultado.to_csv(caminho, index=False)
pd.set_option("display.width", 200)
print("Regiao mais relevante (fracao dos nodulos), por decisao da rede:")
print(pd.crosstab(resultado["maligno_mlp"], resultado["regiao_alta"], normalize="index").round(3))
print(resultado[["shap_" + r for r in NOMES_REGIOES]].describe().round(3))
fidelidade = resultado.groupby(["repeticao", "conjunto"], as_index=False)[["fid_remocao", "fid_deletion"]].mean()
fidelidade.to_csv(os.path.join(PASTA_SAIDA, "fidelidade_shap.csv"), index=False)
print("Fidelidade do SHAP (media e desvio nas divisoes; 0,5 = acaso):")
print(fidelidade.groupby("conjunto")[["fid_remocao", "fid_deletion"]].agg(["mean", "std"]).round(3))
print("SHAP por regiao calculado para", len(resultado), "nodulos (somando as divisoes).")
print("Salvo em:", caminho)
print("Salvo em:", os.path.join(PASTA_SAIDA, "fidelidade_shap.csv"))
