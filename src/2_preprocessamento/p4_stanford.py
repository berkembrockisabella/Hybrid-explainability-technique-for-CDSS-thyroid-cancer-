# Etapa 2 do pipeline: pre-processamento do Stanford Thyroid Ultrasound Cine-clip. Resolve
# os problemas mapeados na etapa 1 e grava a base no formato comum (uma linha por quadro
# escolhido, imagem em tons de cinza, mascara de referencia binaria).
#
# Problemas tratados (ver docs/log_experimento.md, etapa 1):
#   - o cine varre o nodulo: nas pontas o corte pega so a borda (area da mascara cai a 13%
#     da maior, em mediana) -> so entram quadros com area de mascara de pelo menos
#     FRACAO_AREA_MINIMA da maior area do cine; deles, QUADROS_POR_NODULO espacados
#   - mascara com mais de uma regiao (50 nodulos) -> fica a maior regiao
#   - sem ID de paciente (192 nodulos de 167 pacientes) -> grupo = idade + sexo. Junta
#     pacientes diferentes, mas nunca separa o mesmo paciente; o unico par suspeito da
#     etapa 1 (145_/146_) ja tem a mesma idade e sexo
#   - focos dados so como soma -> mesma decomposicao da STN e coluna focos_soma3
#   - vista (transversal ou longitudinal) desconhecida -> sem tratamento (decisao de 02/10);
#     limitacao para a forma
#   - texto e reguas no quadro -> ficam; o recorte em volta do nodulo (etapa 5) os remove
#
# Saidas: data/interim/2_preprocessamento/stanford/imagens/*.png, .../mascaras/*.png e
# data/interim/2_preprocessamento/stanford.csv.

import os
import h5py
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

PASTA = "data/raw/stanford_cine"
SAIDA = "data/interim/2_preprocessamento/stanford"
QUADROS_POR_NODULO = 5
FRACAO_AREA_MINIMA = 0.5
DECOMPOSICAO_FOCOS = {0: (0, 0, 0), 1: (1, 0, 0), 2: (0, 1, 0), 3: (0, 0, 1), 4: (1, 0, 1), 5: (0, 1, 1), 6: (1, 1, 1)}

os.makedirs(os.path.join(SAIDA, "imagens"), exist_ok=True)
os.makedirs(os.path.join(SAIDA, "mascaras"), exist_ok=True)

meta = pd.read_csv(os.path.join(PASTA, "metadata.csv"))
meta["grupo"] = "stanford_g" + meta.groupby(["age", "sex"]).ngroup().astype(str)
arquivo = h5py.File(os.path.join(PASTA, "dataset.hdf5"), "r")
ids_quadros = np.array([valor.decode() for valor in arquivo["annot_id"][:]])
numeros_quadros = np.array([valor.decode() for valor in arquivo["frame_num"][:]])

linhas = []
for _, row in meta.iterrows():
    id_nodulo = "stanford_" + str(row["annot_id"]).rstrip("_")
    posicoes = np.where(ids_quadros == row["annot_id"])[0]
    areas = np.array([int((arquivo["mask"][posicao] > 0).sum()) for posicao in posicoes])
    # quadros do meio da varredura: area de pelo menos FRACAO_AREA_MINIMA da maior
    candidatos = posicoes[areas >= FRACAO_AREA_MINIMA * areas.max()]
    escolhidos = np.unique(candidatos[np.linspace(0, len(candidatos) - 1, QUADROS_POR_NODULO).round().astype(int)])
    focos = int(row["ti_rads_echogenicfoci"])
    macro, periferica, puntiforme = DECOMPOSICAO_FOCOS[focos]
    for posicao in escolhidos:
        id_imagem = id_nodulo + "_q" + numeros_quadros[posicao]
        caminho_imagem = os.path.join(SAIDA, "imagens", id_imagem + ".png").replace("\\", "/")
        caminho_mascara = os.path.join(SAIDA, "mascaras", id_imagem + ".png").replace("\\", "/")
        mascara = arquivo["mask"][posicao] > 0
        componentes, n_regioes = ndimage.label(mascara)
        if n_regioes > 1:
            tamanhos = ndimage.sum(mascara, componentes, range(1, n_regioes + 1))
            mascara = componentes == (int(np.argmax(tamanhos)) + 1)
        Image.fromarray(arquivo["image"][posicao]).save(caminho_imagem)
        Image.fromarray((mascara * 255).astype(np.uint8)).save(caminho_mascara)
        ys, xs = np.nonzero(mascara)
        linhas.append({
            "fonte": "stanford",
            "id_imagem": id_imagem,
            "id_nodulo": id_nodulo,
            "grupo": row["grupo"],
            "imagem": caminho_imagem,
            "mascara_referencia": caminho_mascara,
            "xmin": int(xs.min()), "ymin": int(ys.min()), "xmax": int(xs.max()), "ymax": int(ys.max()),
            "n_regioes_originais": n_regioes,
            "quadro": numeros_quadros[posicao],
            "split_original": "",
            "composition": row["ti_rads_composition"],
            "echogenicity": row["ti_rads_echogenicity"],
            "shape": row["ti_rads_shape"],
            "margin": row["ti_rads_margin"],
            "echogenic_foci": focos,
            "foci_macro": macro,
            "foci_rim": periferica,
            "foci_punctate": puntiforme,
            "focos_soma3": focos == 3,
            "tirads_informado": row["ti_rads_level"],
            "mal": row["histopath_diagnosis"],
            "age": row["age"],
            "sex": "F" if row["sex"] == "Female" else "M",
            "location": row["location"],
            # tamanho em cm nos tres eixos -> maior eixo em mm
            "size_mm": 10 * np.nanmax([row["size_x"], row["size_y"], row["size_z"]]),
        })
arquivo.close()

resultado = pd.DataFrame(linhas)
resultado.to_csv(SAIDA + ".csv", index=False)
print("Stanford pre-processado:", len(resultado), "quadros de", resultado["id_nodulo"].nunique(), "nodulos em", resultado["grupo"].nunique(), "grupos.")
print("Quadros por nodulo:", resultado.groupby("id_nodulo").size().value_counts().sort_index().to_dict())
print("Focos com soma 3 (ambiguos):", int(resultado.drop_duplicates("id_nodulo")["focos_soma3"].sum()))
print("Salvo em:", SAIDA + ".csv")
