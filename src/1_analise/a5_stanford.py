# Etapa 1 do pipeline: analise da base Stanford Thyroid Ultrasound Cine-clip como ela
# veio, antes de qualquer tratamento. Nada em data/raw e alterado. Mesmas quatro
# verificacoes das outras analises:
#   1. integridade e contagens -- metadata.csv x dataset.hdf5, contagens contra o artigo,
#      soma dos pontos ACR x nivel TR, campos ausentes
#   2. pacientes e duplicatas -- a base nao tem ID de paciente (192 nodulos de 167
#      pacientes); quadros quase iguais entre nodulos diferentes indicam o mesmo paciente
#   3. artefatos na imagem -- tamanho, cor, textos, bordas pretas (em QUADROS_POR_NODULO
#      quadros de cada cine)
#   4. anotacoes -- mascara de TODOS os quadros: vazia, mais de uma regiao, area que muda
#      muito ao longo do cine (o nodulo sai do campo)
#
# Saidas em data/interim/1_analise/stanford/: inventario_quadros.csv (quadros amostrados),
# mascaras_por_nodulo.csv, problemas.csv, pares_quase_iguais.csv e mosaicos.
# Demora: le as mascaras dos 17.412 quadros do dataset.hdf5 (~15 GB). Retoma de onde parou.

import os
import hashlib
import h5py
import numpy as np
import pandas as pd
import imagehash
from PIL import Image
from scipy import ndimage

PASTA = "data/raw/stanford_cine"
SAIDA = "data/interim/1_analise/stanford"
QUADROS_POR_NODULO = 5
LIMIAR_COR = 30
LIMIAR_SATURADO = 250
DISTANCIA_QUASE_IGUAL = 4
# artigo (Yamashita et al., 2022): 192 nodulos, 167 pacientes, 17 malignos
DECLARADO = {"nodulos": 192, "malignos": 17}
DESCRITORES = ["ti_rads_composition", "ti_rads_echogenicity", "ti_rads_shape", "ti_rads_margin", "ti_rads_echogenicfoci"]

os.makedirs(SAIDA, exist_ok=True)
problemas = []

# ---------- 1. integridade e contagens ----------
meta = pd.read_csv(os.path.join(PASTA, "metadata.csv"))
arquivo = h5py.File(os.path.join(PASTA, "dataset.hdf5"), "r")
ids_quadros = np.array([valor.decode() for valor in arquivo["annot_id"][:]])
numeros_quadros = np.array([int(valor.decode()) for valor in arquivo["frame_num"][:]])
print("Nodulos no metadata:", len(meta), "| quadros no hdf5:", len(ids_quadros), "| nodulos no hdf5:", len(set(ids_quadros)), "| tamanho do quadro:", arquivo["image"].shape[1:])
real = {"nodulos": len(meta), "malignos": int(meta["histopath_diagnosis"].sum())}
for chave in DECLARADO:
    print("  ", chave, "| artigo:", DECLARADO[chave], "| real:", real[chave])
    if DECLARADO[chave] != real[chave]:
        problemas.append({"verificacao": "1 integridade", "problema": "contagem diferente do artigo: " + chave, "n": real[chave], "total": DECLARADO[chave], "exemplo": ""})
so_meta = sorted(set(meta["annot_id"]) - set(ids_quadros))
so_hdf5 = sorted(set(ids_quadros) - set(meta["annot_id"]))
for texto, lista in [("nodulo do metadata sem quadros no hdf5", so_meta), ("nodulo do hdf5 sem linha no metadata", so_hdf5)]:
    if len(lista) > 0:
        problemas.append({"verificacao": "1 integridade", "problema": texto, "n": len(lista), "total": len(meta), "exemplo": str(lista[:3])})
quadros_por_nodulo = pd.Series(ids_quadros).value_counts()
print("Quadros por nodulo:", quadros_por_nodulo.describe().round(1).to_dict())
meta["soma_pontos"] = meta[DESCRITORES].sum(axis=1)
meta["nivel_pela_soma"] = pd.cut(meta["soma_pontos"], bins=[-1, 1, 2, 3, 6, 100], labels=[1, 2, 3, 4, 5]).astype(int)
for texto, mascara_problema in [
    ("nivel TR diferente do nivel dado pela soma dos pontos", meta["nivel_pela_soma"] != meta["ti_rads_level"]),
    ("descritor ausente", meta[DESCRITORES].isna().any(axis=1)),
    ("idade ou sexo ausente", meta["age"].isna() | meta["sex"].isna()),
    ("tamanho ausente em algum eixo", meta[["size_x", "size_y", "size_z"]].isna().any(axis=1)),
]:
    if mascara_problema.sum() > 0:
        problemas.append({"verificacao": "1 integridade", "problema": texto, "n": int(mascara_problema.sum()), "total": len(meta), "exemplo": meta.loc[mascara_problema, "annot_id"].iloc[0]})
for descritor in DESCRITORES + ["ti_rads_level"]:
    print("  ", descritor, meta[descritor].value_counts().sort_index().to_dict())
problemas.append({"verificacao": "1 integridade", "problema": "descritores ACR tirados do laudo da rotina (nao de releitura para pesquisa); focos dados so como soma (3 = puntiforme OU macro + periferica)", "n": int((meta["ti_rads_echogenicfoci"] == 3).sum()), "total": len(meta), "exemplo": "soma 3"})
problemas.append({"verificacao": "1 integridade", "problema": "malignidade muito rara (17 de 192): nao serve para avaliar malignidade", "n": real["malignos"], "total": len(meta), "exemplo": ""})
grupos_idade_sexo = meta.groupby(["age", "sex"]).ngroups
problemas.append({"verificacao": "2 pacientes", "problema": "base sem ID de paciente (167 pacientes segundo o artigo); idade + sexo formam " + str(grupos_idade_sexo) + " grupos", "n": len(meta), "total": len(meta), "exemplo": "ver pares quase iguais entre nodulos"})

# ---------- 4. mascaras de todos os quadros (retoma de onde parou) ----------
caminho_mascaras = os.path.join(SAIDA, "mascaras_por_nodulo.csv")
ja_medidos = set(pd.read_csv(caminho_mascaras)["annot_id"]) if os.path.exists(caminho_mascaras) else set()
print("Nodulos com mascaras ja medidas:", len(ja_medidos), "de", len(meta))
for annot_id in meta["annot_id"]:
    if annot_id in ja_medidos:
        continue
    posicoes = np.where(ids_quadros == annot_id)[0]
    areas = []
    regioes = []
    for posicao in posicoes:
        mascara = arquivo["mask"][posicao] > 0
        areas.append(int(mascara.sum()))
        regioes.append(int(ndimage.label(mascara)[1]) if mascara.sum() > 0 else 0)
    areas = np.array(areas)
    com_mascara = areas[areas > 0]
    linha = {
        "annot_id": annot_id,
        "n_quadros": len(posicoes),
        "quadros_vazios": int((areas == 0).sum()),
        "quadros_varias_regioes": int((np.array(regioes) > 1).sum()),
        "area_mediana": float(np.median(com_mascara)) if len(com_mascara) > 0 else 0.0,
        # variacao da area ao longo do cine: menor / maior area (perto de 0 = o nodulo some)
        "razao_area_min_max": float(com_mascara.min() / com_mascara.max()) if len(com_mascara) > 0 else 0.0,
    }
    pd.DataFrame([linha]).to_csv(caminho_mascaras, mode="a", header=not os.path.exists(caminho_mascaras), index=False)
mascaras = pd.read_csv(caminho_mascaras).drop_duplicates("annot_id")
for texto, mascara_problema in [
    ("nodulo com quadros de mascara vazia (o nodulo nao aparece em parte do cine)", mascaras["quadros_vazios"] > 0),
    ("nodulo com quadros cuja mascara tem mais de uma regiao", mascaras["quadros_varias_regioes"] > 0),
    ("area da mascara varia mais de 3 vezes ao longo do cine (corte muda muito)", mascaras["razao_area_min_max"] < 1 / 3),
]:
    if mascara_problema.sum() > 0:
        problemas.append({"verificacao": "4 anotacoes", "problema": texto, "n": int(mascara_problema.sum()), "total": len(mascaras), "exemplo": mascaras.loc[mascara_problema, "annot_id"].iloc[0]})

# ---------- 2 e 3. quadros amostrados de cada cine ----------
caminho_medidas = os.path.join(SAIDA, "inventario_quadros.csv")
ja_medidos = set(pd.read_csv(caminho_medidas)["annot_id"]) if os.path.exists(caminho_medidas) else set()
for annot_id in meta["annot_id"]:
    if annot_id in ja_medidos:
        continue
    posicoes = np.where(ids_quadros == annot_id)[0]
    lote = []
    for posicao in np.unique(posicoes[np.linspace(0, len(posicoes) - 1, QUADROS_POR_NODULO).round().astype(int)]):
        cinza = arquivo["image"][posicao]
        # area util: fora dela os pixels sao 0 (borda preta de completar o quadro)
        linhas_uteis = np.where(cinza.max(axis=1) > 0)[0]
        colunas_uteis = np.where(cinza.max(axis=0) > 0)[0]
        lote.append({
            "annot_id": annot_id,
            "posicao": int(posicao),
            "quadro": int(numeros_quadros[posicao]),
            "md5": hashlib.md5(cinza.tobytes()).hexdigest(),
            "phash": str(imagehash.phash(Image.fromarray(cinza))),
            "fracao_saturada": float((cinza >= LIMIAR_SATURADO).mean()),
            "brilho_medio": float(cinza.mean()),
            "largura_util": int(colunas_uteis.max() - colunas_uteis.min() + 1) if len(colunas_uteis) > 0 else 0,
            "altura_util": int(linhas_uteis.max() - linhas_uteis.min() + 1) if len(linhas_uteis) > 0 else 0,
        })
    pd.DataFrame(lote).to_csv(caminho_medidas, mode="a", header=not os.path.exists(caminho_medidas), index=False)
inventario = pd.read_csv(caminho_medidas, dtype={"phash": str}).drop_duplicates("posicao")
print("Area util do quadro (largura x altura), mais comuns:", (inventario["largura_util"].astype(str) + "x" + inventario["altura_util"].astype(str)).value_counts().head(5).to_dict())
problemas.append({"verificacao": "3 artefatos", "problema": "quadros em escala de cinza com bordas pretas de completar (" + str(arquivo["image"].shape[1:]) + "); a area util muda entre os cines", "n": int(inventario[["largura_util", "altura_util"]].drop_duplicates().shape[0]), "total": len(inventario), "exemplo": "tamanhos de area util diferentes"})
saturados = inventario["fracao_saturada"] > 0.002
if saturados.sum() > 0:
    problemas.append({"verificacao": "3 artefatos", "problema": "quadro com mais de 0,2% de pixels quase brancos (textos, calipers, marcas)", "n": int(saturados.sum()), "total": len(inventario), "exemplo": inventario.loc[saturados, "annot_id"].iloc[0]})

# duplicatas: quadros quase iguais entre nodulos diferentes (mesmo paciente ou mesmo cine repetido)
hashes = np.array([int(h, 16) for h in inventario["phash"]], dtype=np.uint64)
distancias = np.bitwise_count(hashes[:, None] ^ hashes[None, :])
pares = pd.DataFrame([(i, j, int(distancias[i, j])) for i, j in zip(*np.where(distancias <= DISTANCIA_QUASE_IGUAL)) if i < j], columns=["i", "j", "distancia"])
if len(pares) > 0:
    for lado in ["i", "j"]:
        pares["nodulo_" + lado] = inventario["annot_id"].values[pares[lado]]
    pares = pares[pares["nodulo_i"] != pares["nodulo_j"]]
    pares.to_csv(os.path.join(SAIDA, "pares_quase_iguais.csv"), index=False)
    if len(pares) > 0:
        problemas.append({"verificacao": "2 duplicatas", "problema": "quadros quase iguais entre nodulos DIFERENTES (mesmo paciente: precisam ficar no mesmo grupo na divisao)", "n": int(pd.concat([pares["nodulo_i"], pares["nodulo_j"]]).nunique()), "total": len(meta), "exemplo": pares["nodulo_i"].iloc[0] + " ~ " + pares["nodulo_j"].iloc[0]})

# ---------- mosaicos: um quadro do meio de 24 cines, com a mascara em vermelho ----------
selecao = inventario.groupby("annot_id").nth(2).sample(min(24, inventario["annot_id"].nunique()), random_state=42)
mosaico = Image.new("RGB", (6 * 200, 4 * 200))
for posicao_mosaico, (_, row) in enumerate(selecao.iterrows()):
    cinza = arquivo["image"][row["posicao"]]
    mascara = arquivo["mask"][row["posicao"]] > 0
    rgb = np.stack([cinza, cinza, cinza], axis=2)
    borda = mascara & ~ndimage.binary_erosion(mascara, iterations=2)
    rgb[borda] = [255, 0, 0]
    miniatura = Image.fromarray(rgb)
    miniatura.thumbnail((200, 200))
    mosaico.paste(miniatura, ((posicao_mosaico % 6) * 200, (posicao_mosaico // 6) * 200))
mosaico.save(os.path.join(SAIDA, "mosaico_aleatorias.png"))
arquivo.close()

resultado = pd.DataFrame(problemas)
resultado.to_csv(os.path.join(SAIDA, "problemas.csv"), index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 120)
print("Problemas encontrados:", len(resultado))
print(resultado.to_string(index=False))
print("Salvo em:", os.path.join(SAIDA, "problemas.csv").replace("\\", "/"))
