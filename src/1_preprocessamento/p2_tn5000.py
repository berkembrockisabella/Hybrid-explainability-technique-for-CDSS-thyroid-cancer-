# Etapa 1 (pre-processamento): TN5000 no formato comum -- uma linha por imagem, imagem em tons
# de cinza, sem as marcas que nao sao ultrassom, e a bbox que serve de entrada para o MedSAM (m1).
#
#   rotulo   campo name do XML de anotacao (0 benigno, 1 maligno)
#   nodulo   cada imagem e um nodulo; sem grupo de paciente nem deduplicacao -- o TN5000 fica
#            inteiro no treino, entao uma imagem repetida nao vaza para validacao ou teste
#   bbox     a do XML, cortada no limite da imagem (1 caso passa da borda)
#   marcas   calipers (cruzes brancas, amarelas ou verdes) e marcas coloridas removidos, e o
#            buraco preenchido pelos vizinhos (cv2.inpaint). Deteccao:
#              marca colorida: diferenca entre o maior e o menor canal acima de LIMIAR_COR
#              cruz branca: linhas finas (2 px) mais claras que os pixels a 3 px de distancia,
#                uma horizontal e uma vertical se cruzando, com bracos curtos (linhas longas sao
#                tecido, como a fascia, e ficam). Os pixels claros perto da cruz (numeros "1",
#                "2") saem junto, ate RAIO_CRUZ px
#            Limitacao: cruzes pequenas de baixo contraste nao sao detectadas. Risco: um foco
#            ecogenico colado na cruz pode ser apagado -- os mosaicos antes/depois servem para conferir
#
# Saidas: data/interim/2_preprocessamento/tn5000/imagens/*.png, mosaico_calipers_*.png e
# data/interim/2_preprocessamento/tn5000.csv. Retoma de onde parou: imagem ja gravada nao e refeita.

import os
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from scipy import ndimage

PASTA = "data/raw/tn5000"
SAIDA = "data/interim/2_preprocessamento/tn5000"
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

os.makedirs(os.path.join(SAIDA, "imagens"), exist_ok=True)

linhas = []
exemplos = []
for nome_xml in sorted(os.listdir(os.path.join(PASTA, "Annotations"))):
    numero = nome_xml.replace(".xml", "")
    objeto = ET.parse(os.path.join(PASTA, "Annotations", nome_xml)).getroot().find("object")
    caixa = objeto.find("bndbox")
    id_imagem = "tn5000_" + numero
    caminho = os.path.join(SAIDA, "imagens", id_imagem + ".png").replace("\\", "/")
    rgb = np.array(Image.open(os.path.join(PASTA, "JPEGImages", numero + ".jpg")).convert("RGB")).astype(int)
    cinza = np.array(Image.open(os.path.join(PASTA, "JPEGImages", numero + ".jpg")).convert("L")).astype(int)
    altura, largura = cinza.shape
    pixels_removidos = np.nan
    if not os.path.exists(caminho):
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
        Image.fromarray(limpa).save(caminho)
        pixels_removidos = int(marca.sum())
        if marca.sum() > 0 and len(exemplos) < 24:
            vermelho = np.stack([cinza] * 3, axis=2).astype(np.uint8)
            vermelho[marca] = [255, 0, 0]
            exemplos.append((vermelho, np.stack([limpa] * 3, axis=2)))
    linhas.append({
        "fonte": "tn5000",
        "id_imagem": id_imagem,
        "id_nodulo": id_imagem,
        "grupo": id_imagem,
        "imagem": caminho,
        "mal": int(objeto.findtext("name")),
        "tirads_informado": np.nan,
        "xmin": max(0.0, float(caixa.findtext("xmin"))),
        "ymin": max(0.0, float(caixa.findtext("ymin"))),
        "xmax": min(float(caixa.findtext("xmax")), largura - 1),
        "ymax": min(float(caixa.findtext("ymax")), altura - 1),
        "pixels_marcador_removidos": pixels_removidos,
    })
    if len(linhas) % 500 == 0:
        print(len(linhas), "imagens processadas")

resultado = pd.DataFrame(linhas)
resultado.to_csv(SAIDA + ".csv", index=False)

# mosaicos antes (marcador em vermelho) e depois, 6 pares por folha -- so das imagens feitas nesta rodada
for folha in range(0, len(exemplos), 6):
    mosaico = Image.new("RGB", (2 * 300, 6 * 220))
    for posicao, (antes, depois) in enumerate(exemplos[folha:folha + 6]):
        for coluna, figura in enumerate([antes, depois]):
            miniatura = Image.fromarray(figura)
            miniatura.thumbnail((300, 220))
            mosaico.paste(miniatura, (coluna * 300, posicao * 220))
    mosaico.save(os.path.join(SAIDA, "mosaico_calipers_" + str(folha // 6 + 1) + ".png"))

print("TN5000 pre-processado:", len(resultado), "imagens.")
print("Malignos:", int(resultado["mal"].sum()), "(", round(100 * resultado["mal"].mean(), 1), "%)")
print("Imagens com marcador removido nesta rodada:", int((resultado["pixels_marcador_removidos"] > 0).sum()))
print("Salvo em:", SAIDA + ".csv")
