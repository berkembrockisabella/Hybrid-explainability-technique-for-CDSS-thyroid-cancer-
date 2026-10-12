# Etapa 1 do pipeline: analise da base ThyroidXL como ela veio, antes de qualquer
# tratamento. Nada em data/raw e alterado. O objetivo e listar os problemas da base para
# a etapa 2 (pre-processamento) decidir o que fazer com cada um.
#
# Verificacoes:
#   1. integridade e contagens -- arquivos, contagens contra o README e o artigo, rotulos
#      ausentes ou impossiveis
#   2. pacientes e duplicatas -- imagens por paciente, imagens iguais ou quase iguais,
#      paciente nos dois splits
#   3. artefatos na imagem -- tamanho, cor (Doppler, marcas coloridas), textos e marcas
#      brancas do aparelho
#   4. anotacoes e vazamento -- contorno e bbox validos, estilo do contorno por classe
#      (numero de vertices do poligono), rotulo escrito no arquivo de anotacao
#
# Saidas em data/interim/1_analise/thyroidxl/:
#   inventario.csv  uma linha por imagem, com as medidas usadas nas verificacoes
#   problemas.csv   uma linha por problema encontrado (verificacao, problema, quantos, exemplo)
#   mosaico_*.png   amostras de imagens para inspecao visual
#
# Demora: le as 11.635 imagens e mascaras (~30 a 60 min). Retoma de onde parou se for
# interrompido.

import os
import json
import hashlib
import numpy as np
import pandas as pd
import imagehash
from PIL import Image
from scipy import ndimage

PASTA = "data/raw/thyroidxl"
SAIDA = "data/interim/1_analise/thyroidxl"
# pixel "colorido": diferenca entre o maior e o menor canal acima disto (Doppler, marcas)
LIMIAR_COR = 30
# pixel "saturado": quase branco puro (textos, calipers, marcas do aparelho)
LIMIAR_SATURADO = 250
# imagens quase iguais: distancia de Hamming entre os hashes perceptuais ate isto (de 64 bits)
DISTANCIA_QUASE_IGUAL = 4
# conclusion do id2info: 1 e 2 maligno (histopatologia, citologia), 3 e 4 benigno (citologia, histopatologia)
MAPA_MALIGNIDADE = {1: 1, 2: 1, 3: 0, 4: 0}

os.makedirs(SAIDA, exist_ok=True)
problemas = []

# ---------- 1. integridade e contagens ----------
info = json.load(open(os.path.join(PASTA, "stats/id2info_eng.json"), encoding="utf-8"))
info_novo = json.load(open(os.path.join(PASTA, "stats/new_id2info.json"), encoding="utf-8"))
pacientes_split = {}
for split in ["train", "test"]:
    for paciente in open(os.path.join(PASTA, "stats", split + "_patients.txt")).read().split():
        pacientes_split[paciente] = split
print("Pacientes no id2info_eng:", len(info), "| no new_id2info:", len(info_novo), "| nas listas de split:", len(pacientes_split))
if len(info_novo) != len(info):
    extras = sorted(set(info_novo) - set(info))
    problemas.append({"verificacao": "1 integridade", "problema": "new_id2info.json tem pacientes que nao estao no id2info_eng.json (nem nas imagens)", "n": len(extras), "total": len(info_novo), "exemplo": ",".join(extras[:3])})

linhas = []
for paciente, dados in info.items():
    nodulo = dados["nodule_1"] or {}
    for nome_imagem in dados["images"]:
        split = pacientes_split.get(paciente, "")
        linhas.append({
            "id_paciente": paciente,
            "imagem": nome_imagem,
            "split": split,
            "arquivo": os.path.join(PASTA, split, "images", nome_imagem).replace("\\", "/"),
            "mascara": os.path.join(PASTA, split, "masks", nome_imagem).replace("\\", "/"),
            "anotacao": os.path.join(PASTA, split, "labels_orig", nome_imagem.replace(".png", ".json")).replace("\\", "/"),
            "age": dados["age"],
            "gender": dados["gender"],
            "conclusion": dados["conclusion"],
            "mal": MAPA_MALIGNIDADE.get(dados["conclusion"], np.nan),
            "tirads": nodulo.get("TIRADS"),
            "width_mm": nodulo.get("Width"),
            "height_mm": nodulo.get("Height"),
            "position": nodulo.get("Position"),
            "tem_nodulo_2": dados["nodule_2"] is not None,
        })
inventario = pd.DataFrame(linhas)
pacientes = inventario.drop_duplicates("id_paciente")
print("Imagens listadas no id2info:", len(inventario), "| pacientes:", inventario["id_paciente"].nunique())

# contagens declaradas no README (lidas a mao do arquivo) contra as reais
declarado = {"pacientes treino": 3275, "imagens treino": 9541, "pacientes teste": 739, "imagens teste": 2094, "imagens total": 11545, "benignos teste": 386, "malignos teste": 453}
real = {
    "pacientes treino": int((pacientes["split"] == "train").sum()),
    "imagens treino": int((inventario["split"] == "train").sum()),
    "pacientes teste": int((pacientes["split"] == "test").sum()),
    "imagens teste": int((inventario["split"] == "test").sum()),
    "imagens total": len(inventario),
    "benignos teste": int(((pacientes["split"] == "test") & (pacientes["mal"] == 0)).sum()),
    "malignos teste": int(((pacientes["split"] == "test") & (pacientes["mal"] == 1)).sum()),
}
for chave in declarado:
    print("  ", chave, "| README:", declarado[chave], "| real:", real[chave])
    if declarado[chave] != real[chave]:
        problemas.append({"verificacao": "1 integridade", "problema": "contagem do README diferente da real: " + chave, "n": real[chave], "total": declarado[chave], "exemplo": "README " + str(declarado[chave]) + ", real " + str(real[chave])})

# arquivos que existem de fato (uma listagem por pasta; mais rapido que conferir um a um)
existentes = set()
for split in ["train", "test"]:
    for pasta in ["images", "masks", "labels_orig"]:
        caminho_pasta = os.path.join(PASTA, split, pasta)
        if os.path.isdir(caminho_pasta):
            existentes.update(os.path.join(caminho_pasta, nome).replace("\\", "/") for nome in os.listdir(caminho_pasta))
for coluna, rotulo in [("arquivo", "imagem"), ("mascara", "mascara"), ("anotacao", "anotacao (labels_orig)")]:
    faltando = ~inventario[coluna].isin(existentes)
    if faltando.sum() > 0:
        problemas.append({"verificacao": "1 integridade", "problema": rotulo + " listada no id2info sem arquivo", "n": int(faltando.sum()), "total": len(inventario), "exemplo": inventario.loc[faltando, "imagem"].iloc[0]})
sem_split = pacientes["split"] == ""
if sem_split.sum() > 0:
    problemas.append({"verificacao": "1 integridade", "problema": "paciente sem split", "n": int(sem_split.sum()), "total": len(pacientes), "exemplo": pacientes.loc[sem_split, "id_paciente"].iloc[0]})

# rotulos ausentes ou impossiveis, por paciente
verificacoes_rotulo = [
    ("idade fora de 10 a 100 anos", ~pacientes["age"].between(10, 100)),
    ("sexo fora de 1/2", ~pacientes["gender"].isin([1, 2])),
    ("conclusion fora de 1 a 4 (malignidade indefinida)", pacientes["mal"].isna()),
    ("TIRADS ausente ou fora de 1 a 5", ~pacientes["tirads"].isin([1, 2, 3, 4, 5])),
    ("largura ou altura ausente", pacientes["width_mm"].isna() | pacientes["height_mm"].isna()),
    ("posicao ausente", pacientes["position"].isna()),
    ("paciente com segundo nodulo descrito (nodule_2), mas imagens sem indicacao de qual nodulo", pacientes["tem_nodulo_2"]),
]
for texto, mascara_problema in verificacoes_rotulo:
    if mascara_problema.sum() > 0:
        problemas.append({"verificacao": "1 integridade", "problema": texto, "n": int(mascara_problema.sum()), "total": len(pacientes), "exemplo": pacientes.loc[mascara_problema, "id_paciente"].iloc[0]})
print("Malignidade por split (pacientes):")
print(pd.crosstab(pacientes["split"], pacientes["mal"]))
print("TIRADS informado x malignidade (pacientes):")
print(pd.crosstab(pacientes["tirads"], pacientes["mal"]))

# ---------- 2, 3 e 4. leitura de cada imagem, mascara e anotacao ----------
# As medidas sao gravadas aos poucos em medidas_imagens.csv: se o script for interrompido,
# a proxima execucao retoma de onde parou (as imagens ja medidas sao puladas)
caminho_medidas = os.path.join(SAIDA, "medidas_imagens.csv")
ja_medidas = set(pd.read_csv(caminho_medidas)["imagem"]) if os.path.exists(caminho_medidas) else set()
pendentes = inventario[~inventario["imagem"].isin(ja_medidas)]
print("Imagens ja medidas:", len(ja_medidas), "| a medir:", len(pendentes))
lote = []
for _, row in pendentes.iterrows():
    medida = {"imagem": row["imagem"]}
    if row["arquivo"] in existentes:
        conteudo = open(row["arquivo"], "rb").read()
        imagem = Image.open(row["arquivo"])
        rgb = np.array(imagem.convert("RGB")).astype(int)
        cinza = np.array(imagem.convert("L"))
        medida.update({
            "md5": hashlib.md5(conteudo).hexdigest(),
            "phash": str(imagehash.phash(Image.fromarray(cinza))),
            "largura": cinza.shape[1],
            "altura": cinza.shape[0],
            "modo": imagem.mode,
            "fracao_colorida": float(((rgb.max(axis=2) - rgb.min(axis=2)) > LIMIAR_COR).mean()),
            "fracao_saturada": float((cinza >= LIMIAR_SATURADO).mean()),
            "brilho_medio": float(cinza.mean()),
        })
    if row["anotacao"] in existentes:
        anotacao = json.load(open(row["anotacao"], encoding="utf-8"))
        medida["rotulo_no_arquivo"] = anotacao.get("label")
        medida["n_vertices"] = len(anotacao.get("all_points_x", []))
    if row["mascara"] in existentes:
        mascara = np.array(Image.open(row["mascara"]).convert("L")) > 127
        medida["area_mascara"] = int(mascara.sum())
        medida["mascara_mesmo_tamanho"] = mascara.shape == (medida.get("altura"), medida.get("largura"))
        medida["n_regioes_mascara"] = int(ndimage.label(mascara)[1])
    lote.append(medida)
    if len(lote) == 200:
        pd.DataFrame(lote).to_csv(caminho_medidas, mode="a", header=not os.path.exists(caminho_medidas), index=False)
        lote = []
        print("medidas gravadas:", len(pd.read_csv(caminho_medidas)), "de", len(inventario))
if len(lote) > 0:
    pd.DataFrame(lote).to_csv(caminho_medidas, mode="a", header=not os.path.exists(caminho_medidas), index=False)
inventario = inventario.merge(pd.read_csv(caminho_medidas, dtype={"phash": str}).drop_duplicates("imagem"), on="imagem", how="left")
inventario.to_csv(os.path.join(SAIDA, "inventario.csv"), index=False)

# ---------- 2. duplicatas e pacientes ----------
print("Imagens por paciente:", inventario.groupby("id_paciente").size().describe().round(2).to_dict())
grupos_md5 = inventario.groupby("md5")["id_paciente"].agg(["size", "nunique"])
iguais = grupos_md5[grupos_md5["size"] > 1]
if len(iguais) > 0:
    problemas.append({"verificacao": "2 duplicatas", "problema": "arquivos identicos (mesmo md5)", "n": int(iguais["size"].sum()), "total": len(inventario), "exemplo": "grupos de pacientes diferentes: " + str(int((iguais["nunique"] > 1).sum()))})
# quase iguais: hash perceptual a ate DISTANCIA_QUASE_IGUAL bits, comparando todas as imagens
hashes = np.array([int(h, 16) if isinstance(h, str) else 0 for h in inventario["phash"]], dtype=np.uint64)
pares = []
for inicio in range(0, len(hashes), 500):
    distancias = np.bitwise_count(hashes[inicio:inicio + 500, None] ^ hashes[None, :])
    for i, j in zip(*np.where(distancias <= DISTANCIA_QUASE_IGUAL)):
        if inicio + i < j:
            pares.append((inicio + i, j, int(distancias[i, j])))
pares = pd.DataFrame(pares, columns=["i", "j", "distancia"])
if len(pares) > 0:
    pares["paciente_i"] = inventario["id_paciente"].values[pares["i"]]
    pares["paciente_j"] = inventario["id_paciente"].values[pares["j"]]
    pares["split_i"] = inventario["split"].values[pares["i"]]
    pares["split_j"] = inventario["split"].values[pares["j"]]
    pares["imagem_i"] = inventario["imagem"].values[pares["i"]]
    pares["imagem_j"] = inventario["imagem"].values[pares["j"]]
    pares.to_csv(os.path.join(SAIDA, "pares_quase_iguais.csv"), index=False)
    entre_pacientes = pares[pares["paciente_i"] != pares["paciente_j"]]
    entre_splits = pares[pares["split_i"] != pares["split_j"]]
    mesmo_paciente = pares[pares["paciente_i"] == pares["paciente_j"]]
    for texto, parte in [("pares de imagens quase iguais do mesmo paciente (redundancia)", mesmo_paciente), ("pares quase iguais entre pacientes DIFERENTES (paciente repetido com outro ID?)", entre_pacientes), ("pares quase iguais entre treino e teste (vazamento)", entre_splits)]:
        if len(parte) > 0:
            problemas.append({"verificacao": "2 duplicatas", "problema": texto, "n": len(parte), "total": len(inventario), "exemplo": parte["imagem_i"].iloc[0] + " ~ " + parte["imagem_j"].iloc[0]})

# ---------- 3. artefatos ----------
print("Tamanhos de imagem (largura x altura), 10 mais comuns:")
print((inventario["largura"].astype(str) + "x" + inventario["altura"].astype(str)).value_counts().head(10))
print("Modos:", inventario["modo"].value_counts().to_dict())
coloridas = inventario["fracao_colorida"] > 0.01
if coloridas.sum() > 0:
    problemas.append({"verificacao": "3 artefatos", "problema": "imagem com mais de 1% de pixels coloridos (Doppler ou marcas coloridas)", "n": int(coloridas.sum()), "total": len(inventario), "exemplo": inventario.loc[coloridas, "imagem"].iloc[0]})
alguma_cor = (inventario["fracao_colorida"] > 0) & ~coloridas
if alguma_cor.sum() > 0:
    problemas.append({"verificacao": "3 artefatos", "problema": "imagem com poucos pixels coloridos (marcas, textos ou calipers coloridos)", "n": int(alguma_cor.sum()), "total": len(inventario), "exemplo": inventario.loc[alguma_cor, "imagem"].iloc[0]})
saturadas = inventario["fracao_saturada"] > 0.002
if saturadas.sum() > 0:
    problemas.append({"verificacao": "3 artefatos", "problema": "imagem com mais de 0,2% de pixels quase brancos (textos, calipers, marcas)", "n": int(saturadas.sum()), "total": len(inventario), "exemplo": inventario.loc[saturadas, "imagem"].iloc[0]})

# ---------- 4. anotacoes e vazamento ----------
print("Rotulo escrito no arquivo de anotacao x malignidade:")
print(pd.crosstab(inventario["rotulo_no_arquivo"], inventario["mal"]))
problemas.append({"verificacao": "4 anotacoes", "problema": "arquivo de anotacao traz o diagnostico escrito (campo label): nao pode entrar em nenhuma etapa automatica", "n": int(inventario["rotulo_no_arquivo"].notna().sum()), "total": len(inventario), "exemplo": str(inventario["rotulo_no_arquivo"].dropna().unique()[:4])})
vazias = inventario["area_mascara"] == 0
if vazias.sum() > 0:
    problemas.append({"verificacao": "4 anotacoes", "problema": "mascara vazia", "n": int(vazias.sum()), "total": len(inventario), "exemplo": inventario.loc[vazias, "imagem"].iloc[0]})
varias_regioes = inventario["n_regioes_mascara"] > 1
if varias_regioes.sum() > 0:
    problemas.append({"verificacao": "4 anotacoes", "problema": "mascara com mais de uma regiao (mais de um nodulo ou contorno quebrado)", "n": int(varias_regioes.sum()), "total": len(inventario), "exemplo": inventario.loc[varias_regioes, "imagem"].iloc[0]})
tamanho_diferente = inventario["mascara_mesmo_tamanho"] == False
if tamanho_diferente.sum() > 0:
    problemas.append({"verificacao": "4 anotacoes", "problema": "mascara com tamanho diferente da imagem", "n": int(tamanho_diferente.sum()), "total": len(inventario), "exemplo": inventario.loc[tamanho_diferente, "imagem"].iloc[0]})
# estilo do contorno por classe: numero de vertices do poligono desenhado pelo anotador.
# AUC pela soma de postos: 0,5 = mesmo estilo nas duas classes
com_vertices = inventario.dropna(subset=["n_vertices", "mal"])
postos = com_vertices["n_vertices"].rank()
n1 = int(com_vertices["mal"].sum())
n0 = len(com_vertices) - n1
auc_vertices = (postos[com_vertices["mal"] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
print("Vertices do poligono por classe (mediana):", com_vertices.groupby("mal")["n_vertices"].median().to_dict(), "| AUC para malignidade:", round(auc_vertices, 3))
if abs(auc_vertices - 0.5) > 0.1:
    problemas.append({"verificacao": "4 anotacoes", "problema": "estilo do contorno muda com o diagnostico (numero de vertices do poligono separa benigno de maligno)", "n": len(com_vertices), "total": len(inventario), "exemplo": "AUC " + str(round(auc_vertices, 3)) + "; mediana de vertices benigno/maligno " + str(com_vertices.groupby("mal")["n_vertices"].median().to_dict())})

# ---------- mosaicos para inspecao visual ----------
for nome, selecao in [("aleatorias", inventario.sample(24, random_state=42)), ("mais_coloridas", inventario.nlargest(24, "fracao_colorida")), ("mais_saturadas", inventario.nlargest(24, "fracao_saturada"))]:
    mosaico = Image.new("RGB", (6 * 200, 4 * 200))
    for posicao, (_, row) in enumerate(selecao.iterrows()):
        miniatura = Image.open(row["arquivo"]).convert("RGB")
        miniatura.thumbnail((200, 200))
        mosaico.paste(miniatura, ((posicao % 6) * 200, (posicao // 6) * 200))
    mosaico.save(os.path.join(SAIDA, "mosaico_" + nome + ".png"))

resultado = pd.DataFrame(problemas)
resultado.to_csv(os.path.join(SAIDA, "problemas.csv"), index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 120)
print("Problemas encontrados:", len(resultado))
print(resultado.to_string(index=False))
print("Salvo em:", os.path.join(SAIDA, "inventario.csv").replace("\\", "/"))
print("Salvo em:", os.path.join(SAIDA, "problemas.csv").replace("\\", "/"))
