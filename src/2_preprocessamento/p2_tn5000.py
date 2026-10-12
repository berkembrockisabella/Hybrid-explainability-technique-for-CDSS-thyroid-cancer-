# Etapa 2 do pipeline: pre-processamento do TN5000. Resolve os problemas mapeados na
# etapa 1 e grava a base no formato comum (uma linha por imagem, imagem em tons de cinza).
#
# Problemas tratados (ver docs/log_experimento.md, etapa 1):
#   - sem ID de paciente e imagens repetidas entre os splits oficiais -> "grupo" de
#     paciente: imagens identicas (mesmo md5) ou quase identicas (hash perceptual a ate
#     DISTANCIA_MESMO_PACIENTE bits) ficam no mesmo grupo. A divisao da etapa 3 e por grupo
#   - o mesmo nodulo repetido (mesma imagem, bbox quase igual) -> fica uma copia
#   - calipers (cruzes brancas, amarelas ou verdes) e marcas coloridas -> removidos e o
#     buraco preenchido pelos vizinhos (inpainting). Deteccao:
#       marca colorida: diferenca entre o maior e o menor canal acima de LIMIAR_COR
#       cruz branca: linhas finas (2 px) mais claras que os pixels a 3 px de distancia,
#         uma horizontal e uma vertical se cruzando, com bracos curtos (linhas longas sao
#         tecido, como a fascia, e ficam). Os pixels claros perto da cruz (numeros "1", "2")
#         saem junto: claros em relacao a mediana local (CONTRASTE_TEXTO), ate RAIO_CRUZ px
#     Ajuste de 03/10: a 1a rodada deixava pontinhos brancos (topo do "1", contorno do "2")
#     que podiam parecer focos puntiformes. Raio 12 -> 16, texto pelo contraste com a
#     mediana local (e nao so brilho > 200) e dilatacao 1 -> 2 (halo do JPEG). Em 22
#     imagens com marcador, os pontos claros que sobravam perto das cruzes cairam de 49
#     para 9 (o resto e tecido); a area removida dobrou (cerca de 950 px por imagem)
#     Limitacao: cruzes pequenas de baixo contraste (a segunda medida, "2+") nao sao
#     detectadas; baixar os limiares gerava cruzes falsas em imagens sem marcador
#     Risco: um foco ecogenico colado na cruz pode ser apagado. O numero de pixels
#     removidos fica na tabela, e os mosaicos antes/depois servem para conferir
#   - bbox fora da imagem (1) -> cortada no limite da imagem
#   - 2 rotulos diferem do artigo (3.574/1.426 contra 3.572/1.428) -> mantidos; limitacao
#
# Saidas: data/interim/2_preprocessamento/tn5000/imagens/*.png,
# data/interim/2_preprocessamento/tn5000.csv e mosaico_calipers_*.png.
# REGRAVAR = True refaz todas as imagens (necessario depois de mudar a deteccao);
# False retoma de onde parou, sem regravar imagem ja gravada.

import os
import numpy as np
import pandas as pd
import cv2
import xml.etree.ElementTree as ET
from PIL import Image
from scipy import ndimage

PASTA = "data/raw/tn5000"
SAIDA = "data/interim/2_preprocessamento/tn5000"
INVENTARIO_ETAPA1 = "data/interim/1_analise/tn5000/inventario.csv"
PARES_ETAPA1 = "data/interim/1_analise/tn5000/pares_quase_iguais.csv"
# imagens a ate 2 bits de distancia foram conferidas na etapa 1: sao o mesmo exame
DISTANCIA_MESMO_PACIENTE = 2
# mesma imagem e bbox com sobreposicao (IoU) acima disto: e o mesmo nodulo repetido
IOU_MESMO_NODULO = 0.5
LIMIAR_COR = 40
# cruz branca: linha 60 niveis mais clara que os vizinhos a 3 px, pixel acima de 150
CONTRASTE_LINHA = 60
BRILHO_MINIMO = 150
# braco da cruz: ao menos 10 pixels de linha numa janela de 15; linha com mais de 30
# pixels numa janela de 41 e estrutura longa (tecido), nao cruz
PIXELS_BRACO = 10
PIXELS_LINHA_LONGA = 30
# raio em volta da cruz onde pixels claros (numeros do caliper) tambem saem
RAIO_CRUZ = 16
# numero do caliper: pixel 50 niveis mais claro que a mediana 11x11 em volta e acima de 130
CONTRASTE_TEXTO = 50
BRILHO_TEXTO = 130
REGRAVAR = True

os.makedirs(os.path.join(SAIDA, "imagens"), exist_ok=True)

# ---------- anotacoes ----------
linhas = []
for nome_xml in sorted(os.listdir(os.path.join(PASTA, "Annotations"))):
    raiz = ET.parse(os.path.join(PASTA, "Annotations", nome_xml)).getroot()
    numero = nome_xml.replace(".xml", "")
    objeto = raiz.find("object")
    caixa = objeto.find("bndbox")
    linhas.append({
        "numero": numero,
        "mal": int(objeto.findtext("name")),
        "xmin": float(caixa.findtext("xmin")), "ymin": float(caixa.findtext("ymin")),
        "xmax": float(caixa.findtext("xmax")), "ymax": float(caixa.findtext("ymax")),
    })
anotacoes = pd.DataFrame(linhas)
splits = {}
for split in ["train", "val", "test"]:
    for numero in open(os.path.join(PASTA, "ImageSets/Main", split + ".txt")).read().split():
        splits[numero] = split
anotacoes["split_original"] = anotacoes["numero"].map(splits)
inventario = pd.read_csv(INVENTARIO_ETAPA1, dtype={"id_imagem": str})[["id_imagem", "md5", "largura", "altura", "fracao_colorida"]]
anotacoes = anotacoes.merge(inventario, left_on="numero", right_on="id_imagem")

# bbox cortada no limite da imagem
fora = (anotacoes["xmin"] < 0) | (anotacoes["ymin"] < 0) | (anotacoes["xmax"] > anotacoes["largura"]) | (anotacoes["ymax"] > anotacoes["altura"])
print("Bbox cortadas no limite da imagem:", int(fora.sum()))
anotacoes["xmin"] = anotacoes["xmin"].clip(lower=0)
anotacoes["ymin"] = anotacoes["ymin"].clip(lower=0)
anotacoes["xmax"] = np.minimum(anotacoes["xmax"], anotacoes["largura"] - 1)
anotacoes["ymax"] = np.minimum(anotacoes["ymax"], anotacoes["altura"] - 1)

# ---------- grupos de paciente: md5 igual ou hash quase igual (uniao de conjuntos) ----------
pai = {numero: numero for numero in anotacoes["numero"]}
ligacoes = [list(grupo) for _, grupo in anotacoes.groupby("md5")["numero"] if len(grupo) > 1]
pares = pd.read_csv(PARES_ETAPA1, dtype={"imagem_i": str, "imagem_j": str})
pares = pares[(pares["distancia"] <= DISTANCIA_MESMO_PACIENTE) & pares["imagem_i"].isin(pai) & pares["imagem_j"].isin(pai)]
ligacoes += [[row["imagem_i"], row["imagem_j"]] for _, row in pares.iterrows()]
for ligacao in ligacoes:
    for numero in ligacao[1:]:
        a, b = ligacao[0], numero
        while pai[a] != a:
            a = pai[a]
        while pai[b] != b:
            b = pai[b]
        pai[b] = a
raizes = {}
for numero in anotacoes["numero"]:
    raiz = numero
    while pai[raiz] != raiz:
        raiz = pai[raiz]
    raizes[numero] = raiz
anotacoes["grupo"] = "tn5000_g" + anotacoes["numero"].map(raizes)
print("Grupos de paciente:", anotacoes["grupo"].nunique(), "| grupos com mais de uma imagem:", int((anotacoes["grupo"].value_counts() > 1).sum()))

# ---------- o mesmo nodulo repetido: mesma imagem (md5) e bbox quase igual ----------
repetidos = set()
for _, grupo in anotacoes.groupby("md5"):
    grupo = grupo.sort_values("numero")
    mantidos = []
    for _, row in grupo.iterrows():
        mesmo = False
        for _, outro in mantidos:
            largura_inter = max(0, min(row["xmax"], outro["xmax"]) - max(row["xmin"], outro["xmin"]))
            altura_inter = max(0, min(row["ymax"], outro["ymax"]) - max(row["ymin"], outro["ymin"]))
            intersecao = largura_inter * altura_inter
            uniao = (row["xmax"] - row["xmin"]) * (row["ymax"] - row["ymin"]) + (outro["xmax"] - outro["xmin"]) * (outro["ymax"] - outro["ymin"]) - intersecao
            if intersecao / uniao > IOU_MESMO_NODULO:
                mesmo = True
        if mesmo:
            repetidos.add(row["numero"])
        else:
            mantidos.append((row["numero"], row))
print("Nodulos repetidos descartados:", len(repetidos))
anotacoes = anotacoes[~anotacoes["numero"].isin(repetidos)].reset_index(drop=True)

# ---------- remocao dos calipers e imagem em cinza ----------
linhas = []
exemplos = []
for _, row in anotacoes.iterrows():
    id_imagem = "tn5000_" + row["numero"]
    caminho = os.path.join(SAIDA, "imagens", id_imagem + ".png").replace("\\", "/")
    linha = {
        "fonte": "tn5000",
        "id_imagem": id_imagem,
        "id_nodulo": id_imagem,
        "grupo": row["grupo"],
        "imagem": caminho,
        "mascara_referencia": "",
        "split_original": row["split_original"],
        "mal": row["mal"],
        "xmin": row["xmin"], "ymin": row["ymin"], "xmax": row["xmax"], "ymax": row["ymax"],
        "doppler": bool(row["fracao_colorida"] > 0.01),
    }
    rgb = np.array(Image.open(os.path.join(PASTA, "JPEGImages", row["numero"] + ".jpg")).convert("RGB")).astype(int)
    cinza = np.array(Image.open(os.path.join(PASTA, "JPEGImages", row["numero"] + ".jpg")).convert("L")).astype(int)
    colorido = (rgb.max(axis=2) - rgb.min(axis=2)) > LIMIAR_COR
    # linhas finas claras: horizontal (comparada com 3 px acima e abaixo) e vertical (3 px aos lados)
    borda = np.pad(cinza, 3, mode="edge")
    fina_h = (cinza - np.maximum(borda[0:-6, 3:-3], borda[6:, 3:-3]) > CONTRASTE_LINHA) & (cinza > BRILHO_MINIMO)
    fina_v = (cinza - np.maximum(borda[3:-3, 0:-6], borda[3:-3, 6:]) > CONTRASTE_LINHA) & (cinza > BRILHO_MINIMO)
    braco_h = ndimage.uniform_filter(fina_h.astype(float), size=(1, 15)) * 15 >= PIXELS_BRACO
    braco_v = ndimage.uniform_filter(fina_v.astype(float), size=(15, 1)) * 15 >= PIXELS_BRACO
    longa_h = ndimage.uniform_filter(fina_h.astype(float), size=(1, 41)) * 41 > PIXELS_LINHA_LONGA
    centro = ndimage.binary_dilation(braco_h, iterations=1) & ndimage.binary_dilation(braco_v, iterations=1) & ~ndimage.binary_dilation(longa_h, iterations=1)
    perto = ndimage.binary_dilation(centro, structure=np.ones((2 * RAIO_CRUZ + 1, 2 * RAIO_CRUZ + 1)))
    mediana = cv2.medianBlur(cinza.astype(np.uint8), 11).astype(int)
    texto = (cinza - mediana > CONTRASTE_TEXTO) & (cinza > BRILHO_TEXTO)
    marca = colorido | (perto & (fina_h | fina_v | texto | (cinza > 200)))
    # dilatacao 2 cobre o halo do JPEG em volta da marca
    marca = ndimage.binary_dilation(marca, iterations=2)
    limpa = cv2.inpaint(cinza.astype(np.uint8), marca.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    linha["n_cruzes"] = int(ndimage.label(centro)[1])
    linha["pixels_marcador_removidos"] = int(marca.sum())
    if REGRAVAR or not os.path.exists(caminho):
        Image.fromarray(limpa).save(caminho)
    if marca.sum() > 0 and len(exemplos) < 24:
        vermelho = np.stack([cinza] * 3, axis=2).astype(np.uint8)
        vermelho[marca] = [255, 0, 0]
        exemplos.append((vermelho, np.stack([limpa] * 3, axis=2)))
    linhas.append(linha)
    if len(linhas) % 500 == 0:
        print(len(linhas), "de", len(anotacoes), "imagens processadas")

resultado = pd.DataFrame(linhas)
resultado.to_csv(SAIDA + ".csv", index=False)

# mosaicos antes (marcador em vermelho) e depois, 6 pares por folha
for folha in range(0, len(exemplos), 6):
    mosaico = Image.new("RGB", (2 * 300, 6 * 220))
    for posicao, (antes, depois) in enumerate(exemplos[folha:folha + 6]):
        for coluna, figura in enumerate([antes, depois]):
            miniatura = Image.fromarray(figura)
            miniatura.thumbnail((300, 220))
            mosaico.paste(miniatura, (coluna * 300, posicao * 220))
    mosaico.save(os.path.join(SAIDA, "mosaico_calipers_" + str(folha // 6 + 1) + ".png"))

print("TN5000 pre-processado:", len(resultado), "imagens em", resultado["grupo"].nunique(), "grupos de paciente.")
if "pixels_marcador_removidos" in resultado.columns:
    com_marcador = resultado["pixels_marcador_removidos"] > 0
    print("Imagens com marcador removido:", int(com_marcador.sum()), "(", round(100 * com_marcador.mean(), 1), "%; o artigo estima 40% com marcadores)")
print("Grupos que cruzam os splits oficiais:", int((resultado.groupby("grupo")["split_original"].nunique() > 1).sum()))
print(resultado.groupby("split_original")["mal"].agg(["size", "mean"]).round(3))
print("Salvo em:", SAIDA + ".csv")
