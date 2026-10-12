# Etapa 2 do pipeline: pre-processamento da STN. Resolve os problemas mapeados na etapa 1
# e grava a base no formato comum (uma linha por vista, imagem em tons de cinza, mascara
# de referencia binaria).
#
# Problemas tratados (ver docs/log_experimento.md, etapa 1):
#   - contorno so existe desenhado numa copia da imagem (-mark.png), em quatro cores ->
#     mascara = maior regiao de pixels que mudam entre a marcada e a original (vale para
#     qualquer cor), com o interior preenchido. Contorno aberto: fechado com uma dilatacao
#     curta; se ainda nao fechar, a vista e descartada (ajuste de 03/10)
#     (Conferido em 03/10: nas 28 vistas de contorno aberto da 1a rodada, a maior regiao
#     alterada muitas vezes NAO e o contorno, e sim a etiqueta verde de medida ("D=22.7 mm")
#     ou o icone "m"; tirar a bbox dela poria o nodulo no lugar errado. Uma regra
#     alternativa (regiao que encerra a maior area, com casco convexo de reserva) acertou
#     16 das 28 e errou 12. Como sao 2,3% das vistas, a opcao mais simples e descarta-las.
#     As 1.167 vistas de contorno fechado nao mudam: 36 conferidas visualmente, todas certas)
#     (Conferido em 02/10: os pixels alterados fora do contorno sao poucos, ruido de
#     compressao nos icones coloridos; nas vistas de contorno fechado, a maior regiao e o
#     contorno)
#   - 10 pacientes com dois nodulos (sXXXXX/Nodule_1 e Nodule_2) -> mesmo grupo de paciente
#   - vistas com arquivo faltando ou com a marcada em outro enquadramento (3) -> descartadas
#   - tingimento azulado do aparelho -> imagem convertida para tons de cinza
#   - focos dados so como soma de pontos -> decomposicao do protocolo (3 = puntiforme;
#     4 = macro + puntiforme; 5 = periferica + puntiforme) e a coluna focos_soma3 marca
#     os casos ambiguos (3 = puntiforme OU macro + periferica)
#   - 1 nodulo com nivel TR diferente da soma (s40046/Nodule_2) -> mantido e marcado
#
# Saidas: data/interim/2_preprocessamento/stn/imagens/*.png, .../mascaras/*.png e
# data/interim/2_preprocessamento/stn.csv.

import os
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

PASTA = "data/raw/stn/STN_v1/STN_v1"
SAIDA = "data/interim/2_preprocessamento/stn"
# pixel que muda mais que isto entre a marcada e a original e parte do contorno
LIMIAR_DIFERENCA = 40
# dilatacoes para fechar um contorno com falhas pequenas
FECHAMENTO = 3
DECOMPOSICAO_FOCOS = {0: (0, 0, 0), 1: (1, 0, 0), 2: (0, 1, 0), 3: (0, 0, 1), 4: (1, 0, 1), 5: (0, 1, 1), 6: (1, 1, 1)}

os.makedirs(os.path.join(SAIDA, "imagens"), exist_ok=True)
os.makedirs(os.path.join(SAIDA, "mascaras"), exist_ok=True)

tabelas = []
for split in ["train", "valid", "test"]:
    tabela = pd.read_csv(os.path.join(PASTA, split + "_meta.csv"), encoding="utf-8-sig")
    tabela["split_original"] = split
    tabelas.append(tabela)
meta = pd.concat(tabelas, ignore_index=True)

linhas = []
descartes = []
for _, row in meta.iterrows():
    id_nodulo = "stn_" + row["sample_id"].replace("/", "_")
    focos = int(row["ti-rads_echogenicfoci"])
    macro, periferica, puntiforme = DECOMPOSICAO_FOCOS[focos]
    soma = row[["ti-rads_composition", "ti-rads_echogenicity", "ti-rads_shape", "ti-rads_margin", "ti-rads_echogenicfoci"]].sum()
    nivel_pela_soma = 1 if soma <= 1 else (2 if soma == 2 else (3 if soma == 3 else (4 if soma <= 6 else 5)))
    for vista, coluna_imagem, coluna_marcada in [("long", "img_long", "ov_long"), ("trans", "img_trans", "ov_trans")]:
        caminho_original = os.path.join(PASTA, str(row[coluna_imagem]))
        caminho_marcada = os.path.join(PASTA, str(row[coluna_marcada]))
        id_imagem = id_nodulo + "_" + vista
        if not os.path.exists(caminho_original) or not os.path.exists(caminho_marcada):
            descartes.append({"id_imagem": id_imagem, "motivo": "arquivo faltando"})
            continue
        original = np.array(Image.open(caminho_original).convert("RGB")).astype(int)
        marcada = np.array(Image.open(caminho_marcada).convert("RGB")).astype(int)
        if original.shape != marcada.shape:
            descartes.append({"id_imagem": id_imagem, "motivo": "marcada em outro enquadramento"})
            continue
        # contorno = maior regiao de pixels alterados (ligacao em 8 vizinhos)
        alterado = np.abs(marcada - original).max(axis=2) > LIMIAR_DIFERENCA
        componentes, n = ndimage.label(alterado, structure=np.ones((3, 3)))
        if n == 0:
            descartes.append({"id_imagem": id_imagem, "motivo": "sem contorno"})
            continue
        tamanhos = ndimage.sum(alterado, componentes, range(1, n + 1))
        contorno = componentes == (int(np.argmax(tamanhos)) + 1)
        # interior preenchido; se o contorno estiver aberto o preenchimento nao cresce
        mascara = ndimage.binary_fill_holes(contorno)
        forma_mascara = "contorno_fechado"
        if mascara.sum() < 2 * contorno.sum():
            mascara = ndimage.binary_fill_holes(ndimage.binary_dilation(contorno, iterations=FECHAMENTO))
            forma_mascara = "contorno_fechado_apos_dilatacao"
        if mascara.sum() < 2 * contorno.sum():
            descartes.append({"id_imagem": id_imagem, "motivo": "contorno aberto"})
            continue
        caminho_imagem = os.path.join(SAIDA, "imagens", id_imagem + ".png").replace("\\", "/")
        caminho_mascara = os.path.join(SAIDA, "mascaras", id_imagem + ".png").replace("\\", "/")
        Image.open(caminho_original).convert("L").save(caminho_imagem)
        linha = {
            "fonte": "stn",
            "id_imagem": id_imagem,
            "id_nodulo": id_nodulo,
            # o paciente e o prefixo do sample_id (s30048/Nodule_1 e Nodule_2 = s30048)
            "grupo": "stn_" + row["sample_id"].split("/")[0],
            "imagem": caminho_imagem,
            "mascara_referencia": caminho_mascara,
            "forma_mascara": forma_mascara,
            "vista": vista,
            "split_original": row["split_original"],
            "composition": row["ti-rads_composition"],
            "echogenicity": row["ti-rads_echogenicity"],
            "shape": row["ti-rads_shape"],
            "margin": row["ti-rads_margin"],
            "echogenic_foci": focos,
            "foci_macro": macro,
            "foci_rim": periferica,
            "foci_punctate": puntiforme,
            "focos_soma3": focos == 3,
            "tirads_informado": row["ti-rads_level"],
            "nivel_inconsistente": nivel_pela_soma != row["ti-rads_level"],
            "location": {"middle": "isthmus"}.get(row["location"], row["location"]),
        }
        Image.fromarray((mascara * 255).astype(np.uint8)).save(caminho_mascara)
        ys, xs = np.nonzero(mascara)
        linha.update({"xmin": int(xs.min()), "ymin": int(ys.min()), "xmax": int(xs.max()), "ymax": int(ys.max())})
        linhas.append(linha)

resultado = pd.DataFrame(linhas)
resultado.to_csv(SAIDA + ".csv", index=False)
pd.DataFrame(descartes).to_csv(os.path.join(SAIDA, "descartes.csv"), index=False)
print("STN pre-processada:", len(resultado), "vistas de", resultado["id_nodulo"].nunique(), "nodulos e", resultado["grupo"].nunique(), "pacientes.")
print("Vistas descartadas:", len(descartes), pd.DataFrame(descartes)["motivo"].value_counts().to_dict() if len(descartes) > 0 else "")
print("Forma da mascara:", resultado["forma_mascara"].value_counts().to_dict())
print("Vistas sem bbox:", int(resultado["xmin"].isna().sum()), "| nodulos com uma vista so:", int((resultado.groupby("id_nodulo").size() == 1).sum()))
print("Focos com soma 3 (ambiguos):", int(resultado.drop_duplicates("id_nodulo")["focos_soma3"].sum()))
print("Salvo em:", SAIDA + ".csv")
