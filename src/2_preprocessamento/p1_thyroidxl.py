# Etapa 2 do pipeline: pre-processamento do ThyroidXL. Resolve os problemas mapeados na
# etapa 1 e grava a base no formato comum (uma linha por imagem; colunas iguais em todas
# as bases; imagem em tons de cinza; mascara de referencia binaria).
#
# Problemas tratados (ver docs/log_experimento.md, etapa 1):
#   - labels_orig traz o diagnostico escrito (campo label) e o estilo do poligono muda com
#     a classe -> labels_orig NUNCA e lido; a malignidade vem so do id2info (conclusion)
#   - mascara anotada com mais de uma regiao (34) -> fica a maior regiao. A mascara anotada
#     e guardada so como referencia (Dice na etapa 4) e fonte da bbox; ela carrega o estilo
#     do anotador e nao deve entrar em nenhuma medida
#   - idade impossivel (39, anos de nascimento) -> idade ausente, valor original guardado
#   - imagens identicas dentro do mesmo paciente (70 arquivos) -> fica uma copia
#   - nodule_2 do id2info -> ignorado (o artigo diz um nodulo por imagem, o mais suspeito)
#   - contagens do README e new_id2info.json -> nao usados
#
# Saidas: data/interim/2_preprocessamento/thyroidxl/imagens/*.png (cinza),
# .../mascaras/*.png (0 ou 255) e data/interim/2_preprocessamento/thyroidxl.csv.
# Retoma de onde parou: imagem ja gravada nao e refeita.

import os
import json
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

PASTA = "data/raw/thyroidxl"
SAIDA = "data/interim/2_preprocessamento/thyroidxl"
INVENTARIO_ETAPA1 = "data/interim/1_analise/thyroidxl/inventario.csv"
# conclusion: 1 e 2 maligno (histopatologia, citologia); 3 e 4 benigno (citologia, histopatologia)
MAPA_MALIGNIDADE = {1: 1, 2: 1, 3: 0, 4: 0}
MAPA_CONFIRMACAO = {1: "histopatologia", 2: "citologia", 3: "citologia", 4: "histopatologia"}
MAPA_SEXO = {1: "M", 2: "F"}

os.makedirs(os.path.join(SAIDA, "imagens"), exist_ok=True)
os.makedirs(os.path.join(SAIDA, "mascaras"), exist_ok=True)

info = json.load(open(os.path.join(PASTA, "stats/id2info_eng.json"), encoding="utf-8"))
pacientes_split = {}
for split in ["train", "test"]:
    for paciente in open(os.path.join(PASTA, "stats", split + "_patients.txt")).read().split():
        pacientes_split[paciente] = split

# imagens repetidas dentro do mesmo paciente: md5 da etapa 1; fica a primeira de cada grupo
inventario = pd.read_csv(INVENTARIO_ETAPA1, dtype={"id_paciente": str})
repetidas = set(inventario[inventario.duplicated(["id_paciente", "md5"], keep="first")]["imagem"])
print("Imagens repetidas no mesmo paciente (descartadas):", len(repetidas))

linhas = []
for paciente, dados in info.items():
    nodulo = dados["nodule_1"] or {}
    split = pacientes_split[paciente]
    # idade impossivel fica ausente (39 pacientes tem o ano de nascimento no lugar)
    idade = dados["age"] if dados["age"] is not None and 10 <= dados["age"] <= 100 else np.nan
    # Position: "Left lobe-upper third" -> lobo (left/right/isthmus) e terco
    posicao = (nodulo.get("Position") or "").lower()
    lobo = "isthmus" if "isthmus" in posicao else ("left" if "left" in posicao else ("right" if "right" in posicao else ""))
    for nome_imagem in dados["images"]:
        if nome_imagem in repetidas:
            continue
        id_imagem = "thyroidxl_" + nome_imagem.replace(".png", "")
        caminho_imagem = os.path.join(SAIDA, "imagens", id_imagem + ".png").replace("\\", "/")
        caminho_mascara = os.path.join(SAIDA, "mascaras", id_imagem + ".png").replace("\\", "/")
        linha = {
            "fonte": "thyroidxl",
            "id_imagem": id_imagem,
            "id_nodulo": "thyroidxl_" + paciente,
            "grupo": "thyroidxl_" + paciente,
            "imagem": caminho_imagem,
            "mascara_referencia": caminho_mascara,
            "split_original": split,
            "mal": MAPA_MALIGNIDADE.get(dados["conclusion"], np.nan),
            "confirmacao": MAPA_CONFIRMACAO.get(dados["conclusion"], ""),
            "tirads_informado": nodulo.get("TIRADS"),
            "age": idade,
            "age_original": dados["age"],
            "sex": MAPA_SEXO.get(dados["gender"], ""),
            "location": lobo,
            "width_mm": nodulo.get("Width"),
            "height_mm": nodulo.get("Height"),
            "size_mm": np.nanmax([nodulo.get("Width") or np.nan, nodulo.get("Height") or np.nan]),
        }
        # mascara anotada: maior regiao; bbox tirada dela
        mascara = np.array(Image.open(os.path.join(PASTA, split, "masks", nome_imagem)).convert("L")) > 127
        componentes, n_regioes = ndimage.label(mascara)
        linha["n_regioes_originais"] = n_regioes
        if n_regioes > 1:
            tamanhos = ndimage.sum(mascara, componentes, range(1, n_regioes + 1))
            mascara = componentes == (int(np.argmax(tamanhos)) + 1)
        if not os.path.exists(caminho_mascara):
            Image.fromarray((mascara * 255).astype(np.uint8)).save(caminho_mascara)
        if not os.path.exists(caminho_imagem):
            Image.open(os.path.join(PASTA, split, "images", nome_imagem)).convert("L").save(caminho_imagem)
        ys, xs = np.nonzero(mascara)
        if len(ys) > 0:
            linha.update({"xmin": int(xs.min()), "ymin": int(ys.min()), "xmax": int(xs.max()), "ymax": int(ys.max())})
        linhas.append(linha)
        if len(linhas) % 1000 == 0:
            print(len(linhas), "imagens processadas")

resultado = pd.DataFrame(linhas)
resultado.to_csv(SAIDA + ".csv", index=False)
print("ThyroidXL pre-processado:", len(resultado), "imagens de", resultado["id_nodulo"].nunique(), "pacientes.")
print("Por split e malignidade (pacientes):")
print(resultado.drop_duplicates("id_nodulo").groupby(["split_original", "mal"]).size())
print("Idades ausentes (impossiveis):", int(resultado.drop_duplicates("id_nodulo")["age"].isna().sum()))
print("Sem bbox (mascara vazia):", int(resultado["xmin"].isna().sum()))
print("Salvo em:", SAIDA + ".csv")
