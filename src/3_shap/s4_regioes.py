# Etapa 3 do pipeline, parte 1: divide cada recorte em tres regioes -- os "jogadores" do SHAP por regiao (s5).
#
#   interior  dentro da mascara do MedSAM, menos a faixa da borda
#   borda     faixa dos dois lados do contorno, com largura LARGURA_BORDA x o maior lado do nodulo (caixa da
#             mascara no recorte) -- proporcional ao nodulo; como todo recorte tem lado = 1,6 x o maior lado do
#             nodulo, no recorte de 224 a faixa fica perto de 7 px; minimo de 1 pixel
#   entorno   o resto do recorte (inclui o preto de fora da imagem, quando o recorte passa da borda)
# A faixa sai da distancia de cada pixel ao contorno (scipy, distance_transform_edt), dentro e fora da mascara.
# Achados ACR em cada regiao: composicao, ecogenicidade e focos no interior; forma e margem na borda;
# extensao extratireoidiana no entorno.
#
# So o ThyroidXL: o SHAP e calculado so na validacao e no teste, que sao do ThyroidXL.
# Mascara vazia (nao ha nenhuma hoje): o recorte inteiro menos a margem vira interior -- valor neutro em vez de
# descartar a imagem.
#
# Roda sem GPU. Retoma de onde parou (regiao ja gravada nao e refeita). Antes: m2_recortes.py. Saidas:
#   data/interim/regioes/<id_imagem>.png   0 entorno, 1 borda, 2 interior (224 x 224)
#   data/interim/regioes/mosaico.png       16 recortes com as regioes, para conferir
#   data/processed/3_shap/regioes.csv      caminho e fracao de cada regiao

import os
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import distance_transform_edt

ENTRADA = "data/interim/4_preparacao/imagens.csv"
PASTA = "data/interim/regioes"
SAIDA = "data/processed/3_shap/regioes.csv"
LARGURA_BORDA = 0.05
SEMENTE = 42
# cores do mosaico: entorno sem cor, borda laranja, interior roxo
CORES = {1: (216, 90, 48), 2: (127, 119, 221)}

imagens = pd.read_csv(ENTRADA, low_memory=False)
imagens = imagens[imagens["fonte"] == "thyroidxl"].reset_index(drop=True)
os.makedirs(PASTA, exist_ok=True)
os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
linhas = []
for _, row in imagens.iterrows():
    caminho = os.path.join(PASTA, row["id_imagem"] + ".png").replace("\\", "/")
    mascara = np.array(Image.open(row["mascara_recorte"]).convert("L")) > 0
    lado = mascara.shape[0]
    if not mascara.any():
        # margem de 30% de cada lado: o nodulo ocupa o centro do recorte
        margem = int(round(lado * 0.3 / 1.6))
        mascara[margem:lado - margem, margem:lado - margem] = True
    ys, xs = np.nonzero(mascara)
    largura_borda = max(1.0, LARGURA_BORDA * max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1))
    if not os.path.exists(caminho):
        # distancia ao contorno: dentro da mascara (ate o fundo) e fora (ate a mascara)
        distancia_dentro = distance_transform_edt(mascara)
        distancia_fora = distance_transform_edt(~mascara)
        regioes = np.zeros(mascara.shape, dtype=np.uint8)
        regioes[mascara] = 2
        regioes[(mascara & (distancia_dentro <= largura_borda)) | (~mascara & (distancia_fora <= largura_borda))] = 1
        Image.fromarray(regioes).save(caminho)
    else:
        regioes = np.array(Image.open(caminho))
    linhas.append({"id_imagem": row["id_imagem"], "id_nodulo": row["id_nodulo"], "regioes": caminho, "largura_borda_px": largura_borda,
        "frac_interior": (regioes == 2).mean(), "frac_borda": (regioes == 1).mean(), "frac_entorno": (regioes == 0).mean()})
    if len(linhas) % 2000 == 0:
        print(len(linhas), "de", len(imagens), "imagens")

resultado = pd.DataFrame(linhas)
resultado.to_csv(SAIDA, index=False)

# mosaico para conferencia visual
amostra = resultado.sample(16, random_state=SEMENTE)
mosaico = Image.new("RGB", (4 * 224, 4 * 224))
for posicao, (_, row) in enumerate(amostra.iterrows()):
    recorte = np.array(Image.open(imagens.set_index("id_imagem").at[row["id_imagem"], "recorte"]).convert("RGB"), dtype=np.float32)
    regioes = np.array(Image.open(row["regioes"]))
    for valor, cor in CORES.items():
        recorte[regioes == valor] = 0.6 * recorte[regioes == valor] + 0.4 * np.array(cor)
    mosaico.paste(Image.fromarray(recorte.astype(np.uint8)), ((posicao % 4) * 224, (posicao // 4) * 224))
mosaico.save(os.path.join(PASTA, "mosaico.png"))

print(resultado[["frac_interior", "frac_borda", "frac_entorno", "largura_borda_px"]].describe().round(3))
print("Interior vazio (deve ser 0):", int((resultado["frac_interior"] == 0).sum()))
print("Regioes feitas para", len(resultado), "imagens.")
print("Salvo em:", SAIDA)
