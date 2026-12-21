# Etapa 1 (pre-processamento): TN3K no formato comum -- uma linha por imagem, imagem em tons de cinza e a bbox
# que serve de entrada para o MedSAM (m1). Base acrescentada em 18/11/2026.
#
#   base     TN3K (Gong et al., 2021 e 2022): 3.493 imagens de 2.421 pacientes, sem ID de paciente nos arquivos
#   rotulo   label4trainval.csv e label4test.csv: 0 benigno, 1 maligno (README dos autores, TRFE-Net)
#   uso      so treino, como o TN5000 -- sem ID de paciente nao da para dividir por paciente, e sem nivel TR a base
#            nao entra no conhecimento de fundo. O split oficial (trainval/test) nao e usado: as duas partes entram
#            no treino. Os nomes se repetem entre as partes (0000.jpg nas duas), entao a parte vai no id_imagem
#   nodulo   cada imagem e um nodulo; sem deduplicacao (fica toda no treino)
#   bbox     da mascara do nodulo (JPEG: limiar 127), maior regiao -- serve so de entrada do MedSAM; mascara vazia
#            fica com a imagem inteira (valor neutro em vez de descartar). Rotulo e por imagem: com mais de um
#            nodulo na imagem, fica o maior (limitacao)
#   marcas   NAO removidas (decisao de 18/11/2026). A TN3K tem linhas pontilhadas de medida, cruzes pequenas e
#            numeros; a remocao do TN5000 (p2) so pega as pontas das cruzes, e um detector proprio testado em 40
#            imagens apagou tecido e focos ecogenicos e ainda deixou linhas. Os artigos de classificacao que usam a
#            TN3K nao removem as marcas. Limitacao declarada: as marcas podem virar atalho no treino (Lin et al.,
#            2024, em ultrassom fetal)
#   calibration.json  nao e usado (sem documentacao dos autores)
#
# Saidas: data/interim/2_preprocessamento/tn3k/imagens/*.png e data/interim/2_preprocessamento/tn3k.csv.
# Retoma de onde parou: imagem ja gravada nao e refeita.

import os
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

PASTA = "data/raw/tn3k/datasets/datasets/tn3k"
SAIDA = "data/interim/2_preprocessamento/tn3k"
PARTES = {"trainval": "label4trainval.csv", "test": "label4test.csv"}

os.makedirs(os.path.join(SAIDA, "imagens"), exist_ok=True)

linhas = []
for parte, arquivo_rotulos in PARTES.items():
    rotulos = pd.read_csv(os.path.join(PASTA, arquivo_rotulos), header=None, names=["arquivo", "mal"])
    for _, row in rotulos.iterrows():
        id_imagem = "tn3k_" + parte + "_" + row["arquivo"].replace(".jpg", "")
        caminho = os.path.join(SAIDA, "imagens", id_imagem + ".png").replace("\\", "/")
        if not os.path.exists(caminho):
            Image.open(os.path.join(PASTA, parte + "-image", row["arquivo"])).convert("L").save(caminho)
        # bbox da maior regiao da mascara do nodulo
        mascara = np.array(Image.open(os.path.join(PASTA, parte + "-mask", row["arquivo"])).convert("L")) > 127
        altura, largura = mascara.shape
        componentes, n_regioes = ndimage.label(mascara)
        if n_regioes > 1:
            tamanhos = ndimage.sum(mascara, componentes, range(1, n_regioes + 1))
            mascara = componentes == (int(np.argmax(tamanhos)) + 1)
        ys, xs = np.nonzero(mascara)
        if len(ys) == 0:
            ys, xs = np.array([0, altura - 1]), np.array([0, largura - 1])
        linhas.append({
            "fonte": "tn3k",
            "id_imagem": id_imagem,
            "id_nodulo": id_imagem,
            "grupo": id_imagem,
            "imagem": caminho,
            "mal": int(row["mal"]),
            "tirads_informado": np.nan,
            "xmin": int(xs.min()), "ymin": int(ys.min()), "xmax": int(xs.max()), "ymax": int(ys.max()),
            "regioes_mascara": n_regioes,
        })
        if len(linhas) % 500 == 0:
            print(len(linhas), "imagens processadas")

resultado = pd.DataFrame(linhas)
resultado.to_csv(SAIDA + ".csv", index=False)
print("TN3K pre-processado:", len(resultado), "imagens.")
print("Malignos:", int(resultado["mal"].sum()), "(", round(100 * resultado["mal"].mean(), 1), "%)")
print("Imagens com mais de um nodulo na mascara:", int((resultado["regioes_mascara"] > 1).sum()), "| mascara vazia:", int((resultado["regioes_mascara"] == 0).sum()))
print("Salvo em:", SAIDA + ".csv")
