# Etapa 10 do protocolo v7, parte 10.1: o modelo olha para o nodulo? Grad-CAM
# (pytorch-grad-cam) do extrator escolhido numa amostra de recortes, por caracteristica.
#
# Modelo: o da dobra 0, primeira semente, salvo pelo t1_treinar.py em models/extrator/.
# Para cada cabeca, o mapa explica a classe prevista (focos: a saida sim/nao do tipo).
# Amostra: ate N_POR_CLASSE nodulos por classe do teste interno da STN (rotulo conhecido)
# e N_BASE_FINAL nodulos sorteados do ThyroidXL e do TN5000.
# Medidas objetivas (fracao da "energia" do mapa em cada regiao do recorte):
#   fracao_central  quadrado central, onde fica a bbox do nodulo (com 30% de margem, o
#                   nodulo ocupa de 0,1875 a 0,8125 do lado, ou 39% da area). Bem acima de
#                   0,39: o modelo olha o nodulo; perto ou abaixo: olha a borda (atalho)
#   fracao_anel     faixa de LARGURA_ANEL de cada lado do contorno do MedSAM -- e onde a
#                   margem e o foco periferico deveriam aparecer; o quadrado central nao
#                   separa contorno de interior
#   fracao_dentro   interior do nodulo, sem o anel
#   enriquecimento  fracao / area da regiao: 1 = mapa espalhado ao acaso; acima de 1 = o
#                   mapa se concentra na regiao
# Focos: o mapa explica a saida conforme a previsao (logito se "sim", menos o logito se
# "nao"). Explicar "sim" num recorte previsto "nao" dava mapa quase vazio, e a fracao
# baixa desses recortes era artefato, nao atalho.
# O mapa vem do ultimo bloco da MobileNetV2 (7x7): o anel e mais fino que uma celula do
# mapa, entao a medida mostra tendencia, nao detalhe do contorno.
#
# Rodar no Windows (GPU opcional). Saidas em data/processed/6_avaliacao/gradcam/:
# <caracteristica>.png (mosaico: recorte com o mapa por cima) e fracao_central.csv.

import os
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

RODADA = "mobilenetv2_100_peso_lr0.0001_bnfixa"
BACKBONE = "mobilenetv2_100.ra_in1k"
MODELO = os.path.join("models/extrator", RODADA, "dobra_0.pt")
IMAGENS = "data/interim/4_preparacao/imagens.csv"
SAIDA = "data/processed/6_avaliacao/gradcam"
CABECAS = {"composition": 3, "echogenicity": 4, "shape": 2, "margin": 3}
FOCOS = ["foci_macro", "foci_rim", "foci_punctate"]
MAPA_CLASSES = {"shape": {0: 0, 3: 1}, "margin": {0: 0, 2: 1, 3: 2}}
N_POR_CLASSE = 4
N_BASE_FINAL = 8
INICIO, FIM = 0.1875, 0.8125
# meia largura do anel em volta do contorno, como fracao do lado do recorte (6% de 224 = 13 px)
LARGURA_ANEL = 0.06

os.makedirs(SAIDA, exist_ok=True)
dispositivo = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- modelo salvo pelo t1 ----------
rede = timm.create_model(BACKBONE, pretrained=False, num_classes=0)
modelo = nn.ModuleDict({"backbone": rede, "focos": nn.Linear(rede.num_features, len(FOCOS))})
for nome, n_classes in CABECAS.items():
    modelo[nome] = nn.Linear(rede.num_features, n_classes)
modelo.load_state_dict(torch.load(MODELO, map_location="cpu"))
modelo = modelo.to(dispositivo).eval()
configuracao = timm.data.resolve_data_config(model=rede)
configuracao["crop_pct"] = 1.0
transformacao = timm.data.create_transform(**configuracao)
tamanho = configuracao["input_size"][1]
# ultima camada convolucional do backbone: onde o Grad-CAM e calculado
camada = [rede.blocks[-1]]

# ---------- amostra ----------
imagens = pd.read_csv(IMAGENS, low_memory=False).drop_duplicates("id_nodulo")
gerador = np.random.default_rng(42)
amostras = {}
for nome in list(CABECAS) + FOCOS:
    teste = imagens[(imagens["divisao"] == "teste_interno") & imagens[nome].notna()]
    partes = [grupo.sample(min(N_POR_CLASSE, len(grupo)), random_state=42) for _, grupo in teste.groupby(nome)]
    partes += [imagens[imagens["fonte"] == fonte].sample(min(N_BASE_FINAL, int((imagens["fonte"] == fonte).sum())), random_state=42) for fonte in ["thyroidxl", "tn5000"]]
    amostras[nome] = pd.concat(partes)

linhas = []
for nome, amostra in amostras.items():
    # modelo que devolve so as saidas desta caracteristica (backbone + cabeca)
    cabeca = modelo["focos"] if nome in FOCOS else modelo[nome]
    parcial = nn.Sequential(modelo["backbone"], cabeca)
    gradcam = GradCAM(model=parcial, target_layers=camada)
    quadros = []
    for _, row in amostra.iterrows():
        recorte = Image.open(row["recorte"]).convert("RGB")
        x = transformacao(recorte)[None].to(dispositivo)
        with torch.no_grad():
            saida = parcial(x)[0]
        if nome in FOCOS:
            indice = FOCOS.index(nome)
            previsto = int(torch.sigmoid(saida[indice]) > 0.5)
            # "nao" previsto: o mapa explica o "nao" (menos o logito)
            sinal = 1.0 if previsto == 1 else -1.0
            alvo = lambda s, i=indice, k=sinal: k * s[..., i]
        else:
            indice = int(saida.argmax())
            previsto = indice
            alvo = ClassifierOutputTarget(indice)
        mapa = gradcam(input_tensor=x, targets=[alvo])[0]
        energia = max(mapa.sum(), 1e-8)
        a, b = int(INICIO * tamanho), int(FIM * tamanho)
        fracao = mapa[a:b, a:b].sum() / energia

        # mascara do MedSAM no mesmo recorte do m2_recortes.py (quadrado com 30% de margem,
        # preto fora da imagem), reduzida ao tamanho do mapa
        mascara = np.array(Image.open(row["mascara_medsam"]).convert("L")) > 0
        assert mascara.shape[::-1] == Image.open(row["imagem"]).size, row["id_imagem"]
        lado = int(row["lado_recorte_px"])
        x0 = int(round((row["bx0"] + row["bx1"]) / 2 - lado / 2))
        y0 = int(round((row["by0"] + row["by1"]) / 2 - lado / 2))
        altura, largura = mascara.shape
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(largura, x0 + lado), min(altura, y0 + lado)
        quadrado = np.zeros((lado, lado), dtype=np.uint8)
        quadrado[ya - y0:yb - y0, xa - x0:xb - x0] = mascara[ya:yb, xa:xb] * 255
        nodulo = np.array(Image.fromarray(quadrado).resize((tamanho, tamanho), Image.NEAREST)) > 0
        passos = max(1, int(round(LARGURA_ANEL * tamanho)))
        anel = binary_dilation(nodulo, iterations=passos) & ~binary_erosion(nodulo, iterations=passos)
        dentro = nodulo & ~anel
        fracao_anel = mapa[anel].sum() / energia
        fracao_dentro = mapa[dentro].sum() / energia

        linhas.append({"caracteristica": nome, "fonte": row["fonte"], "id_nodulo": row["id_nodulo"], "rotulo": row[nome], "previsto_indice": previsto,
                       "fracao_central": fracao, "fracao_anel": fracao_anel, "area_anel": anel.mean(), "enriquecimento_anel": fracao_anel / max(anel.mean(), 1e-8),
                       "fracao_dentro": fracao_dentro, "area_dentro": dentro.mean(), "enriquecimento_dentro": fracao_dentro / max(dentro.mean(), 1e-8)})
        fundo = np.array(recorte.resize((tamanho, tamanho), Image.BILINEAR), dtype=np.float32) / 255
        quadro = show_cam_on_image(fundo, mapa, use_rgb=True)
        # contorno do MedSAM em branco, para conferir no mosaico se o mapa cai na borda
        quadro[nodulo & ~binary_erosion(nodulo, iterations=1)] = 255
        quadros.append(Image.fromarray(quadro))
    # mosaico: 8 por linha
    colunas = 8
    mosaico = Image.new("RGB", (colunas * tamanho, int(np.ceil(len(quadros) / colunas)) * tamanho))
    for i, quadro in enumerate(quadros):
        mosaico.paste(quadro, ((i % colunas) * tamanho, (i // colunas) * tamanho))
    mosaico.save(os.path.join(SAIDA, nome + ".png"))
    print(nome, ": mosaico com", len(quadros), "recortes")

resultado = pd.DataFrame(linhas)
caminho = os.path.join(SAIDA, "fracao_central.csv").replace("\\", "/")
resultado.to_csv(caminho, index=False)
pd.set_option("display.width", 200)
print("Fracao media da energia do Grad-CAM no quadrado central (area = 0,39):")
print(resultado.pivot_table(index="caracteristica", columns="fonte", values="fracao_central", aggfunc="mean").round(2))
print("Enriquecimento medio no anel do contorno e no interior (1 = ao acaso):")
print(resultado.pivot_table(index="caracteristica", columns="fonte", values=["enriquecimento_anel", "enriquecimento_dentro"], aggfunc="mean").round(2))
print("Focos, por previsao (0 = nao, 1 = sim):")
print(resultado[resultado["caracteristica"].isin(FOCOS)].groupby(["caracteristica", "previsto_indice"])[["fracao_central", "enriquecimento_anel", "enriquecimento_dentro"]].mean().round(2))
print("Grad-CAM calculado para", len(resultado), "recortes.")
print("Salvo em:", SAIDA)
