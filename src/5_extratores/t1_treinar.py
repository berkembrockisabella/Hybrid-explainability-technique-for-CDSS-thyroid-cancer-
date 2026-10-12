# Etapa 8 do protocolo v7: ajuste fino (transfer learning) de um backbone com uma cabeca
# por caracteristica ACR, treinadas juntas (multitarefa), nas 5 dobras do treino da STN,
# repetido com cada SEMENTE. Sem saida de malignidade: o rotulo de cancer nunca entra.
#
# Cabecas (etapas 2 e 8.1):
#   composition 3 classes | echogenicity 4 | shape 2 (0 mais larga, 1 mais alta) |
#   margin 3 (0 lisa ou mal definida, 1 lobulada ou irregular, 2 extensao) |
#   focos 3 saidas sim/nao (macro, periferico, puntiforme) -- "nenhum" e as tres em nao
# Perda: entropia cruzada nas de uma classe, entropia cruzada binaria nos focos; soma das
# cabecas, cada uma multiplicada pelo seu PESO_TAREFAS (1 por padrao). Rotulo ausente nao entra (ignore_index nas classes, mascara nos focos).
#
# DESBALANCEAMENTO (etapa 8.3, escolhido na validacao cruzada so com o USFM):
#   "nenhum"           referencia
#   "peso"             peso por classe na perda (compute_class_weight; pos_weight nos focos)
#   "focal"            MONAI FocalLoss (gamma 2) no lugar das entropias cruzadas
#   "sobreamostragem"  WeightedRandomSampler: chance do nodulo = (1 / frequencia da sua
#                      classe mais rara) ** 0,5 -- a raiz evita repetir os mesmos poucos
#                      nodulos centenas de vezes por epoca --, dividida entre as suas imagens
#
# Entrada (etapa 6.5): transform do timm com a entrada e a normalizacao do pre-treino de
# cada backbone, crop_pct = 1, uma unica reamostragem. Aumento so no treino (etapa 8.5,
# torchvision.transforms.v2): espelhamento horizontal, rotacao ate 10 graus, brilho e
# contraste leves -- nada que mude o rotulo ACR.
# Otimizacao (etapa 8.4), igual para todos os backbones: AdamW (decaimento 0,05), taxa
# TAXA_BACKBONE no backbone e 1e-3 nas cabecas, cosseno, ate 30 epocas, parada antecipada
# (paciencia 6) pela perda em 10% dos pacientes do treino de cada dobra, lote 16, precisao
# mista.
#
# Previsoes, por imagem e por semente:
#   "fora_da_dobra"  cada dobra prevista pelo modelo que nao a viu (validacao cruzada)
#   "media_dobras"   teste interno, teste externo (Stanford) e, com PREVER_BASE_FINAL,
#                    ThyroidXL e TN5000: media dos 5 modelos das dobras, sem treino a mais
#
# Opcoes da investigacao de 09/10/2026 (fora do protocolo v7, decididas depois do Grad-CAM;
# com os valores padrao a rodada e identica as anteriores e o NOME nao muda):
#   LP_FT     primeiras LP_FT epocas so com as cabecas (backbone congelado e em modo de
#             avaliacao), depois tudo liberado -- cabeca aleatoria com o backbone livre pode
#             deformar o que o pre-treino ja sabe (Kumar et al., ICLR 2022). A agenda cosseno
#             conta desde a epoca 0, e a paciencia so comeca a contar depois das LP_FT epocas
#   BN_FIXA   BatchNorm do backbone com as estatisticas do pre-treino (modo de avaliacao) --
#             lote 16 so com STN reestima media e variancia no dominio da STN; escala e
#             deslocamento continuam treinando. Sem efeito no USFM (LayerNorm)
#   TAMANHO   lado da entrada do modelo (None = entrada nativa do backbone). Recorte mediano
#             da STN tem 166 px: em 224 a maioria ja e ampliada, entao o ganho esperado e pequeno
#   COM_STANFORD  etapa 3a: o Stanford entra no treino, dividido nas mesmas N dobras por
#             paciente (StratifiedGroupKFold pela classe mais rara do nodulo, como o d1 faz
#             na STN). Deixa de ser teste externo: a previsao dele passa a ser fora da dobra,
#             e a medida externa vira o nivel TR do ThyroidXL (v6_comparar_rodadas.py)
#
# Rodar no Windows com GPU. Sem DataLoader com processos paralelos (no Windows exigiriam
# if __name__ == "__main__"). Saida: data/processed/5_extratores/<NOME>/previsoes.csv e
# config.json; modelos das dobras da primeira semente em models/extrator/<NOME>/.

import os
import sys
import copy
import json
import random
from functools import partial
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.v2 as T
from PIL import Image
from monai.losses import FocalLoss
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import WeightedRandomSampler

# "densenet121.tv_in1k", "inception_v3.tv_in1k", "mobilenetv2_100.ra_in1k",
# "efficientnet_b3.ra2_in1k" ou "usfm"
BACKBONE = "mobilenetv2_100.ra_in1k"
DESBALANCEAMENTO = "peso"
# ViT costuma pedir taxa menor no ajuste que as CNNs (etapa 8.4)
TAXA_BACKBONE = 5e-5 if BACKBONE == "usfm" else 1e-4
PREVER_BASE_FINAL = True
# peso de cada caracteristica na perda total (1 = como as outras); mais peso numa
# caracteristica fraca faz o treino dar mais atencao a ela, as custas das outras
PESO_TAREFAS = {"composition": 1.0, "echogenicity": 1.0, "shape": 1.0, "margin": 1.0, "foci_macro": 1.0, "foci_rim": 1.0, "foci_punctate": 1.0}
NOME = BACKBONE.split(".")[0] + "_" + DESBALANCEAMENTO + "_lr" + format(TAXA_BACKBONE, "g")
# so entra no nome quando algum peso muda (as rodadas anteriores mantem o nome)
NOME += "".join("_" + nome + format(peso, "g") for nome, peso in PESO_TAREFAS.items() if peso != 1.0)
LP_FT = 0
TAMANHO = None
BN_FIXA = False
COM_STANFORD = False
assert TAMANHO is None or BACKBONE != "usfm", "o USFM foi construido para 224"
if LP_FT > 0:
    NOME += "_lpft" + str(LP_FT)
if BN_FIXA:
    NOME += "_bnfixa"
if TAMANHO is not None:
    NOME += "_r" + str(TAMANHO)
if COM_STANFORD:
    NOME += "_com_stanford"
SEMENTES = [42, 7, 123]
ENTRADA = "data/interim/4_preparacao/imagens.csv"
PASTA_SAIDA = os.path.join("data/processed/5_extratores", NOME)
# modelos das dobras da primeira semente, para o Grad-CAM (etapa 10.1, v4_gradcam.py)
PASTA_MODELOS = os.path.join("models/extrator", NOME)
USFM_PESOS = "models/usfm/USFM_latest.pth"
TAXA_CABECAS = 1e-3
LOTE = 16
EPOCAS = 30
PACIENCIA = 6
CABECAS = {"composition": 3, "echogenicity": 4, "shape": 2, "margin": 3}
MAPA_CLASSES = {"shape": {0: 0, 3: 1}, "margin": {0: 0, 2: 1, 3: 2}}
FOCOS = ["foci_macro", "foci_rim", "foci_punctate"]

dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
usar_amp = dispositivo == "cuda"
os.makedirs(PASTA_SAIDA, exist_ok=True)
json.dump({"nome": NOME, "backbone": BACKBONE, "desbalanceamento": DESBALANCEAMENTO, "taxa_backbone": TAXA_BACKBONE, "taxa_cabecas": TAXA_CABECAS, "sementes": SEMENTES, "lote": LOTE, "epocas": EPOCAS, "paciencia": PACIENCIA, "prever_base_final": PREVER_BASE_FINAL, "peso_tarefas": PESO_TAREFAS, "lp_ft": LP_FT, "bn_fixa": BN_FIXA, "tamanho": TAMANHO, "com_stanford": COM_STANFORD}, open(os.path.join(PASTA_SAIDA, "config.json"), "w"), indent=2)
print("Rodada:", NOME, "| dispositivo:", dispositivo)

# ---------- dados ----------
dados = pd.read_csv(ENTRADA, low_memory=False)
if not PREVER_BASE_FINAL:
    dados = dados[dados["divisao"] != "base_final"]
dados = dados.reset_index(drop=True)
if COM_STANFORD:
    # estrato de cada nodulo do Stanford: a sua classe mais rara (frequencias do proprio
    # Stanford) -- mesma regra do d1_dividir.py, para cada dobra receber os casos raros
    stanford = dados[dados["fonte"] == "stanford"].drop_duplicates("id_nodulo").reset_index(drop=True)
    colunas_estrato = list(CABECAS) + FOCOS
    frequencias = {coluna: stanford[coluna].value_counts(normalize=True) for coluna in colunas_estrato}
    estratos = []
    for _, row in stanford.iterrows():
        candidatos = [(frequencias[coluna].get(row[coluna], 1.0), coluna + "=" + str(int(row[coluna]))) for coluna in colunas_estrato if not pd.isna(row[coluna])]
        estratos.append(min(candidatos)[1] if candidatos else "sem_rotulo")
    n_dobras = len(dados.loc[dados["divisao"] == "treino", "dobra"].unique())
    # estrato com menos nodulos que dobras nao da para espalhar -- vira "raro"
    contagem = pd.Series(estratos).value_counts()
    estratos = [estrato if contagem[estrato] >= n_dobras else "raro" for estrato in estratos]
    divisor = StratifiedGroupKFold(n_splits=n_dobras, shuffle=True, random_state=42)
    for dobra, (_, indices) in enumerate(divisor.split(stanford, estratos, groups=stanford["grupo"])):
        ids = stanford.loc[indices, "id_nodulo"]
        dados.loc[dados["id_nodulo"].isin(ids), "dobra"] = float(dobra)
    dados.loc[dados["fonte"] == "stanford", "divisao"] = "treino"
    print("Stanford no treino:", len(stanford), "nodulos,", stanford["grupo"].nunique(), "pacientes")
    print(dados[dados["fonte"] == "stanford"].drop_duplicates("id_nodulo")["dobra"].value_counts().sort_index())
alvos = {}
for nome in CABECAS:
    valores = dados[nome].map(MAPA_CLASSES[nome]) if nome in MAPA_CLASSES else dados[nome]
    alvos[nome] = torch.tensor(valores.fillna(-1).astype(int).values)
alvo_focos = torch.tensor(dados[FOCOS].fillna(0).values, dtype=torch.float32)
focos_conhecidos = torch.tensor(dados[FOCOS].notna().values)
treino_stn = np.where(dados["divisao"] == "treino")[0]
fora_do_treino = np.where(dados["divisao"] != "treino")[0]
dobras = sorted(dados.loc[treino_stn, "dobra"].unique())
# recortes do treino na memoria (poucos); o resto e lido do disco na previsao
recortes_treino = {i: Image.open(dados.at[i, "recorte"]).convert("RGB") for i in treino_stn}
print("Imagens de treino:", len(treino_stn), "| dobras:", len(dobras), "| imagens so previstas:", len(fora_do_treino))
print(dados.drop_duplicates("id_nodulo").groupby(["fonte", "divisao"]).size())

# ---------- pesos do USFM (mesma carga das outras etapas) ----------
if BACKBONE == "usfm":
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
    configuracao = {"input_size": (3, 224, 224), "interpolation": "bicubic", "mean": timm.data.IMAGENET_DEFAULT_MEAN, "std": timm.data.IMAGENET_DEFAULT_STD}
else:
    configuracao = timm.data.resolve_data_config(model=timm.create_model(BACKBONE, pretrained=False, num_classes=0))
configuracao["crop_pct"] = 1.0
if TAMANHO is not None:
    configuracao["input_size"] = (3, TAMANHO, TAMANHO)
entrada_modelo = timm.data.create_transform(**configuracao)
aumento = T.Compose([T.RandomHorizontalFlip(), T.RandomRotation(10), T.ColorJitter(brightness=0.1, contrast=0.1)])
print("Entrada:", configuracao["input_size"], configuracao["interpolation"])

linhas = []
for semente in SEMENTES:
    soma_fora = None
    for dobra in dobras:
        random.seed(semente)
        np.random.seed(semente)
        torch.manual_seed(semente)
        teste = treino_stn[dados.loc[treino_stn, "dobra"].values == dobra]
        resto = treino_stn[dados.loc[treino_stn, "dobra"].values != dobra]
        # 10% dos pacientes do treino da dobra para a parada antecipada
        interno, parada = next(GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=semente).split(resto, groups=dados["grupo"].values[resto]))
        treino, parada = resto[interno], resto[parada]
        print("===== semente", semente, "| dobra", int(dobra), "| treino", len(treino), "| parada", len(parada), "| teste", len(teste))

        # ---------- modelo ----------
        if BACKBONE == "usfm":
            rede = VisionTransformer(img_size=224, patch_size=16, in_chans=3, num_classes=0, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True, drop_path_rate=0.1, init_values=0.1, use_abs_pos_emb=False, use_rel_pos_bias=True, use_shared_rel_pos_bias=False, use_mean_pooling=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))
            carga = rede.load_state_dict(pesos_usfm, strict=False)
            assert all(chave.startswith("fc_norm") or "relative_position_index" in chave for chave in carga.missing_keys), carga.missing_keys
        else:
            rede = timm.create_model(BACKBONE, pretrained=True, num_classes=0)
        modelo = nn.ModuleDict({"backbone": rede, "focos": nn.Linear(rede.num_features, len(FOCOS))})
        for nome, n_classes in CABECAS.items():
            modelo[nome] = nn.Linear(rede.num_features, n_classes)
        modelo = modelo.to(dispositivo)
        cabecas = [p for nome, m in modelo.items() if nome != "backbone" for p in m.parameters()]
        otimizador = torch.optim.AdamW([{"params": modelo["backbone"].parameters(), "lr": TAXA_BACKBONE}, {"params": cabecas, "lr": TAXA_CABECAS}], weight_decay=0.05)
        agenda = torch.optim.lr_scheduler.CosineAnnealingLR(otimizador, T_max=EPOCAS)
        escalador = torch.amp.GradScaler("cuda", enabled=usar_amp)

        # ---------- perdas conforme o DESBALANCEAMENTO ----------
        perdas_classes, perda_focos = {}, None
        for nome, n_classes in CABECAS.items():
            peso = None
            if DESBALANCEAMENTO == "peso":
                presentes = alvos[nome][treino].numpy()
                presentes = presentes[presentes >= 0]
                peso = np.ones(n_classes, dtype=np.float32)
                classes = np.unique(presentes)
                peso[classes] = compute_class_weight("balanced", classes=classes, y=presentes)
                peso = torch.tensor(peso, dtype=torch.float32, device=dispositivo)
            perdas_classes[nome] = nn.CrossEntropyLoss(weight=peso, ignore_index=-1)
        if DESBALANCEAMENTO == "peso":
            conhecidos = focos_conhecidos[treino]
            positivos = (alvo_focos[treino] * conhecidos).sum(0)
            negativos = conhecidos.sum(0) - positivos
            perda_focos = nn.BCEWithLogitsLoss(pos_weight=(negativos / positivos.clamp(min=1)).to(dispositivo), reduction="none")
        else:
            perda_focos = nn.BCEWithLogitsLoss(reduction="none")
        focal_classes = FocalLoss(to_onehot_y=True, use_softmax=True, gamma=2.0)
        focal_focos = FocalLoss(gamma=2.0, reduction="none")
        peso_focos = torch.tensor([PESO_TAREFAS[nome] for nome in FOCOS], dtype=torch.float32, device=dispositivo)

        # sobreamostragem: chance de sorteio de cada imagem do treino
        amostrador = None
        if DESBALANCEAMENTO == "sobreamostragem":
            nodulos_treino = dados.iloc[treino].drop_duplicates("id_nodulo").set_index("id_nodulo")
            frequencia_minima = pd.Series(1.0, index=nodulos_treino.index)
            for coluna in list(CABECAS) + FOCOS:
                frequencia = nodulos_treino[coluna].map(nodulos_treino[coluna].value_counts(normalize=True))
                frequencia_minima = np.minimum(frequencia_minima, frequencia.fillna(1.0))
            ids = dados["id_nodulo"].values[treino]
            imagens_por_nodulo = pd.Series(ids).value_counts()
            peso_imagem = (frequencia_minima ** -0.5).loc[ids].values / imagens_por_nodulo.loc[ids].values
            amostrador = WeightedRandomSampler(torch.tensor(peso_imagem, dtype=torch.double), num_samples=len(treino), replacement=True, generator=torch.Generator().manual_seed(semente))

        melhor_perda, melhor_estado, sem_melhora = np.inf, None, 0
        for epoca in range(EPOCAS):
            ordem = treino[list(amostrador)] if amostrador is not None else np.random.permutation(treino)
            perdas_epoca = {}
            for fase, indices in [("treino", ordem), ("parada", parada)]:
                modelo.train(fase == "treino")
                # LP-FT: backbone sem gradiente nas primeiras epocas (o AdamW pula parametro sem
                # gradiente, entao nem o decaimento de peso mexe nele)
                congelado = fase == "treino" and epoca < LP_FT
                for parametro in modelo["backbone"].parameters():
                    parametro.requires_grad = not congelado
                if congelado:
                    modelo["backbone"].eval()
                elif fase == "treino" and BN_FIXA:
                    for camada in modelo["backbone"].modules():
                        if isinstance(camada, nn.modules.batchnorm._BatchNorm):
                            camada.eval()
                soma, n_lotes = 0.0, 0
                for inicio in range(0, len(indices), LOTE):
                    lote = indices[inicio:inicio + LOTE]
                    x = torch.stack([entrada_modelo(aumento(recortes_treino[i]) if fase == "treino" else recortes_treino[i]) for i in lote]).to(dispositivo)
                    with torch.set_grad_enabled(fase == "treino"):
                        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=usar_amp):
                            vetor = modelo["backbone"](x)
                            saidas = {nome: modelo[nome](vetor).float() for nome in list(CABECAS) + ["focos"]}
                        perda = torch.zeros((), device=dispositivo)
                        for nome in CABECAS:
                            alvo = alvos[nome][lote].to(dispositivo)
                            if not (alvo >= 0).any():
                                continue
                            if DESBALANCEAMENTO == "focal":
                                validos = alvo >= 0
                                perda = perda + PESO_TAREFAS[nome] * focal_classes(saidas[nome][validos], alvo[validos][:, None])
                            else:
                                perda = perda + PESO_TAREFAS[nome] * perdas_classes[nome](saidas[nome], alvo)
                        mascara = focos_conhecidos[lote].to(dispositivo)
                        if mascara.any():
                            alvo = alvo_focos[lote].to(dispositivo)
                            elementos = focal_focos(saidas["focos"], alvo) if DESBALANCEAMENTO == "focal" else perda_focos(saidas["focos"], alvo)
                            perda = perda + (elementos * peso_focos)[mascara].mean()
                    if fase == "treino":
                        otimizador.zero_grad()
                        escalador.scale(perda).backward()
                        escalador.step(otimizador)
                        escalador.update()
                    soma += perda.item()
                    n_lotes += 1
                perdas_epoca[fase] = soma / max(1, n_lotes)
            agenda.step()
            print("epoca", epoca + 1, "| perda treino", round(perdas_epoca["treino"], 4), "| perda parada", round(perdas_epoca["parada"], 4))
            if perdas_epoca["parada"] < melhor_perda:
                melhor_perda, melhor_estado, sem_melhora = perdas_epoca["parada"], copy.deepcopy(modelo.state_dict()), 0
            elif epoca >= LP_FT:
                sem_melhora += 1
                if sem_melhora >= PACIENCIA:
                    print("Parada antecipada na epoca", epoca + 1)
                    break
        modelo.load_state_dict(melhor_estado)
        if semente == SEMENTES[0]:
            os.makedirs(PASTA_MODELOS, exist_ok=True)
            torch.save(melhor_estado, os.path.join(PASTA_MODELOS, "dobra_" + str(int(dobra)) + ".pt"))
        modelo.eval()

        # ---------- previsao: a dobra de fora e tudo o que nao e treino ----------
        for origem, indices in [("fora_da_dobra", teste), ("media_dobras", fora_do_treino)]:
            partes = []
            for inicio in range(0, len(indices), 64):
                lote = indices[inicio:inicio + 64]
                x = torch.stack([entrada_modelo(recortes_treino[i] if i in recortes_treino else Image.open(dados.at[i, "recorte"]).convert("RGB")) for i in lote]).to(dispositivo)
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=usar_amp):
                    vetor = modelo["backbone"](x)
                    colunas = [torch.softmax(modelo[nome](vetor).float(), dim=1) for nome in CABECAS] + [torch.sigmoid(modelo["focos"](vetor).float())]
                partes.append(torch.cat(colunas, dim=1).cpu().numpy())
            matriz = np.concatenate(partes) if partes else np.zeros((0, sum(CABECAS.values()) + len(FOCOS)))
            if origem == "fora_da_dobra":
                for i, indice in enumerate(indices):
                    linhas.append({"semente": semente, "indice": indice, "origem": origem, "valores": matriz[i]})
            else:
                # media dos modelos das dobras: soma aqui, divide depois
                soma_fora = matriz if soma_fora is None else soma_fora + matriz
        del modelo, melhor_estado
        if dispositivo == "cuda":
            torch.cuda.empty_cache()
    for i, indice in enumerate(fora_do_treino):
        linhas.append({"semente": semente, "indice": indice, "origem": "media_dobras", "valores": soma_fora[i] / len(dobras)})

# ---------- tabela de previsoes ----------
nomes = [nome + "_" + str(c) for nome, n in CABECAS.items() for c in range(n)] + FOCOS
resultado = pd.DataFrame([r["valores"] for r in linhas], columns=["p_" + n for n in nomes])
resultado.insert(0, "origem", [r["origem"] for r in linhas])
resultado.insert(0, "semente", [r["semente"] for r in linhas])
controle = dados.iloc[[r["indice"] for r in linhas]][["fonte", "id_imagem", "id_nodulo", "grupo", "divisao", "dobra"]].reset_index(drop=True)
resultado = pd.concat([controle, resultado], axis=1)
resultado.insert(0, "rodada", NOME)
caminho = os.path.join(PASTA_SAIDA, "previsoes.csv").replace("\\", "/")
resultado.to_csv(caminho, index=False)
print("Previsoes para", resultado["id_imagem"].nunique(), "imagens e", len(SEMENTES), "sementes.")
print(resultado.groupby(["origem", "divisao"])["id_imagem"].nunique())
print("Salvo em:", caminho)
