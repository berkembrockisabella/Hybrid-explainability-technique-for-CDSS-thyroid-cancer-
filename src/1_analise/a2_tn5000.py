# Etapa 1 do pipeline: analise da base TN5000 como ela veio, antes de qualquer
# tratamento. Nada em data/raw e alterado. Mesmas quatro verificacoes da analise do
# ThyroidXL (a1_thyroidxl.py):
#   1. integridade e contagens -- XML x imagem, contagens contra o artigo, rotulos
#   2. pacientes e duplicatas -- a base nao tem ID de paciente: imagens quase iguais em
#      splits diferentes indicam o mesmo paciente dos dois lados (vazamento)
#   3. artefatos na imagem -- tamanho, cor, textos e calipers
#   4. anotacoes e vazamento -- bbox valida, mais de um objeto por imagem, tamanho e
#      proporcao da bbox por classe
#
# Saidas em data/interim/1_analise/tn5000/: inventario.csv, problemas.csv,
# pares_quase_iguais.csv e mosaico_*.png. Retoma de onde parou se for interrompido.

import os
import hashlib
import numpy as np
import pandas as pd
import imagehash
import xml.etree.ElementTree as ET
from PIL import Image

PASTA = "data/raw/tn5000"
SAIDA = "data/interim/1_analise/tn5000"
LIMIAR_COR = 30
LIMIAR_SATURADO = 250
DISTANCIA_QUASE_IGUAL = 4
# artigo (Zhang et al., 2025, secao Data Records): 5.000 imagens, 3.572 malignas e 1.428 benignas
DECLARADO = {"imagens": 5000, "malignas": 3572, "benignas": 1428}

os.makedirs(SAIDA, exist_ok=True)
problemas = []

# ---------- 1. integridade e contagens ----------
imagens_existentes = set(os.listdir(os.path.join(PASTA, "JPEGImages")))
anotacoes_existentes = set(os.listdir(os.path.join(PASTA, "Annotations")))
splits = {}
for split in ["train", "val", "test", "trainval"]:
    caminho = os.path.join(PASTA, "ImageSets/Main", split + ".txt")
    splits[split] = set(open(caminho).read().split()) if os.path.exists(caminho) else set()
print("Imagens:", len(imagens_existentes), "| XML:", len(anotacoes_existentes), "| split:", {k: len(v) for k, v in splits.items()})

linhas = []
for nome_xml in sorted(anotacoes_existentes):
    raiz = ET.parse(os.path.join(PASTA, "Annotations", nome_xml)).getroot()
    numero = nome_xml.replace(".xml", "")
    objetos = raiz.findall("object")
    tamanho = raiz.find("size")
    linha = {
        "id_imagem": numero,
        "arquivo_declarado": raiz.findtext("filename"),
        "arquivo": os.path.join(PASTA, "JPEGImages", numero + ".jpg").replace("\\", "/"),
        "largura_xml": int(tamanho.findtext("width")),
        "altura_xml": int(tamanho.findtext("height")),
        "n_objetos": len(objetos),
        "rotulos": ",".join(sorted(set(objeto.findtext("name") for objeto in objetos))),
        "split": ",".join(nome for nome in ["train", "val", "test"] if numero in splits[nome]),
    }
    if len(objetos) > 0:
        caixa = objetos[0].find("bndbox")
        linha.update({c: float(caixa.findtext(c)) for c in ["xmin", "ymin", "xmax", "ymax"]})
    linhas.append(linha)
inventario = pd.DataFrame(linhas)
inventario["mal"] = pd.to_numeric(inventario["rotulos"], errors="coerce")

sem_xml = sorted(set(nome.replace(".jpg", "") for nome in imagens_existentes) - set(inventario["id_imagem"]))
sem_imagem = ~(inventario["id_imagem"] + ".jpg").isin(imagens_existentes)
for texto, n, exemplo in [("imagem sem XML de anotacao", len(sem_xml), sem_xml[:1]), ("XML sem imagem", int(sem_imagem.sum()), list(inventario.loc[sem_imagem, "id_imagem"][:1]))]:
    if n > 0:
        problemas.append({"verificacao": "1 integridade", "problema": texto, "n": n, "total": len(inventario), "exemplo": str(exemplo)})
nome_diferente = inventario["arquivo_declarado"] != inventario["id_imagem"] + ".jpg"
if nome_diferente.sum() > 0:
    problemas.append({"verificacao": "1 integridade", "problema": "nome de arquivo no XML diferente do nome do XML", "n": int(nome_diferente.sum()), "total": len(inventario), "exemplo": inventario.loc[nome_diferente, "id_imagem"].iloc[0]})
real = {"imagens": len(inventario), "malignas": int((inventario["mal"] == 1).sum()), "benignas": int((inventario["mal"] == 0).sum())}
for chave in DECLARADO:
    print("  ", chave, "| artigo:", DECLARADO[chave], "| real:", real[chave])
    if DECLARADO[chave] != real[chave]:
        problemas.append({"verificacao": "1 integridade", "problema": "contagem diferente do artigo: " + chave, "n": real[chave], "total": DECLARADO[chave], "exemplo": ""})
rotulo_estranho = inventario["mal"].isna()
if rotulo_estranho.sum() > 0:
    problemas.append({"verificacao": "1 integridade", "problema": "rotulo fora de 0/1 ou objetos com rotulos diferentes na mesma imagem", "n": int(rotulo_estranho.sum()), "total": len(inventario), "exemplo": inventario.loc[rotulo_estranho, "rotulos"].iloc[0]})

# splits: cada imagem em exatamente um de train/val/test; trainval = train + val
sem_split = inventario["split"] == ""
varios_splits = inventario["split"].str.contains(",")
for texto, mascara_problema in [("imagem fora de train/val/test", sem_split), ("imagem em mais de um split", varios_splits)]:
    if mascara_problema.sum() > 0:
        problemas.append({"verificacao": "1 integridade", "problema": texto, "n": int(mascara_problema.sum()), "total": len(inventario), "exemplo": inventario.loc[mascara_problema, "id_imagem"].iloc[0]})
if splits["trainval"] != (splits["train"] | splits["val"]):
    problemas.append({"verificacao": "1 integridade", "problema": "trainval.txt diferente de train + val", "n": len(splits["trainval"] ^ (splits["train"] | splits["val"])), "total": len(splits["trainval"]), "exemplo": ""})
print("Malignidade por split:")
print(pd.crosstab(inventario["split"], inventario["mal"]))
problemas.append({"verificacao": "2 duplicatas", "problema": "base sem ID de paciente: o split oficial e por imagem e o mesmo paciente pode estar em treino e teste", "n": len(inventario), "total": len(inventario), "exemplo": "ver pares quase iguais entre splits"})

# ---------- 2, 3 e 4. leitura de cada imagem (retoma de onde parou) ----------
caminho_medidas = os.path.join(SAIDA, "medidas_imagens.csv")
ja_medidas = set(pd.read_csv(caminho_medidas, dtype={"id_imagem": str})["id_imagem"]) if os.path.exists(caminho_medidas) else set()
pendentes = inventario[~inventario["id_imagem"].isin(ja_medidas) & ~sem_imagem]
print("Imagens ja medidas:", len(ja_medidas), "| a medir:", len(pendentes))
lote = []
for _, row in pendentes.iterrows():
    conteudo = open(row["arquivo"], "rb").read()
    imagem = Image.open(row["arquivo"])
    rgb = np.array(imagem.convert("RGB")).astype(int)
    cinza = np.array(imagem.convert("L"))
    lote.append({
        "id_imagem": row["id_imagem"],
        "md5": hashlib.md5(conteudo).hexdigest(),
        "phash": str(imagehash.phash(Image.fromarray(cinza))),
        "largura": cinza.shape[1],
        "altura": cinza.shape[0],
        "modo": imagem.mode,
        "fracao_colorida": float(((rgb.max(axis=2) - rgb.min(axis=2)) > LIMIAR_COR).mean()),
        "fracao_saturada": float((cinza >= LIMIAR_SATURADO).mean()),
        "brilho_medio": float(cinza.mean()),
    })
    if len(lote) == 200:
        pd.DataFrame(lote).to_csv(caminho_medidas, mode="a", header=not os.path.exists(caminho_medidas), index=False)
        lote = []
        print("medidas gravadas:", len(pd.read_csv(caminho_medidas)), "de", len(inventario))
if len(lote) > 0:
    pd.DataFrame(lote).to_csv(caminho_medidas, mode="a", header=not os.path.exists(caminho_medidas), index=False)
inventario = inventario.merge(pd.read_csv(caminho_medidas, dtype={"id_imagem": str, "phash": str}).drop_duplicates("id_imagem"), on="id_imagem", how="left")
inventario.to_csv(os.path.join(SAIDA, "inventario.csv"), index=False)

# ---------- 2. duplicatas ----------
grupos_md5 = inventario.groupby("md5")["split"].agg(["size", "nunique"])
iguais = grupos_md5[grupos_md5["size"] > 1]
if len(iguais) > 0:
    problemas.append({"verificacao": "2 duplicatas", "problema": "arquivos identicos (mesmo md5)", "n": int(iguais["size"].sum()), "total": len(inventario), "exemplo": "grupos em splits diferentes: " + str(int((iguais["nunique"] > 1).sum()))})
hashes = np.array([int(h, 16) if isinstance(h, str) else 0 for h in inventario["phash"]], dtype=np.uint64)
pares = []
for inicio in range(0, len(hashes), 500):
    distancias = np.bitwise_count(hashes[inicio:inicio + 500, None] ^ hashes[None, :])
    for i, j in zip(*np.where(distancias <= DISTANCIA_QUASE_IGUAL)):
        if inicio + i < j:
            pares.append((inicio + i, j, int(distancias[i, j])))
pares = pd.DataFrame(pares, columns=["i", "j", "distancia"])
if len(pares) > 0:
    for lado in ["i", "j"]:
        pares["imagem_" + lado] = inventario["id_imagem"].values[pares[lado]]
        pares["split_" + lado] = inventario["split"].values[pares[lado]]
        pares["mal_" + lado] = inventario["mal"].values[pares[lado]]
    pares.to_csv(os.path.join(SAIDA, "pares_quase_iguais.csv"), index=False)
    for texto, parte in [("pares de imagens quase iguais (provavel mesmo paciente)", pares), ("pares quase iguais em splits diferentes (vazamento entre treino e teste)", pares[pares["split_i"] != pares["split_j"]]), ("pares quase iguais com diagnosticos diferentes (rotulo contraditorio)", pares[pares["mal_i"] != pares["mal_j"]])]:
        if len(parte) > 0:
            problemas.append({"verificacao": "2 duplicatas", "problema": texto, "n": len(parte), "total": len(inventario), "exemplo": parte["imagem_i"].iloc[0] + " ~ " + parte["imagem_j"].iloc[0]})

# ---------- 3. artefatos ----------
print("Tamanhos de imagem (largura x altura), 10 mais comuns:")
print((inventario["largura"].astype(str) + "x" + inventario["altura"].astype(str)).value_counts().head(10))
tamanho_diferente = (inventario["largura"] != inventario["largura_xml"]) | (inventario["altura"] != inventario["altura_xml"])
if tamanho_diferente.sum() > 0:
    problemas.append({"verificacao": "1 integridade", "problema": "tamanho da imagem diferente do declarado no XML", "n": int(tamanho_diferente.sum()), "total": len(inventario), "exemplo": inventario.loc[tamanho_diferente, "id_imagem"].iloc[0]})
for texto, mascara_problema in [
    ("imagem com mais de 1% de pixels coloridos (Doppler ou marcas coloridas)", inventario["fracao_colorida"] > 0.01),
    ("imagem com poucos pixels coloridos (marcas, textos ou calipers coloridos)", (inventario["fracao_colorida"] > 0) & (inventario["fracao_colorida"] <= 0.01)),
    ("imagem com mais de 0,2% de pixels quase brancos (textos, calipers, marcas)", inventario["fracao_saturada"] > 0.002),
]:
    if mascara_problema.sum() > 0:
        problemas.append({"verificacao": "3 artefatos", "problema": texto, "n": int(mascara_problema.sum()), "total": len(inventario), "exemplo": inventario.loc[mascara_problema, "id_imagem"].iloc[0]})
# cor e saturacao por classe: se uma classe tem mais marcas, o modelo pode aprender a marca
for medida in ["fracao_colorida", "fracao_saturada", "brilho_medio", "largura"]:
    parte = inventario.dropna(subset=[medida, "mal"])
    postos = parte[medida].rank()
    n1 = int(parte["mal"].sum())
    n0 = len(parte) - n1
    auc = (postos[parte["mal"] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    print("AUC de", medida, "para malignidade:", round(auc, 3))
    if abs(auc - 0.5) > 0.1:
        problemas.append({"verificacao": "4 vazamento", "problema": "propriedade da imagem separa benigno de maligno: " + medida + " (aparelho ou marcas diferentes por classe)", "n": len(parte), "total": len(inventario), "exemplo": "AUC " + str(round(auc, 3))})

# ---------- 4. anotacoes ----------
varios_objetos = inventario["n_objetos"] > 1
sem_objeto = inventario["n_objetos"] == 0
caixa_invalida = (inventario["xmax"] <= inventario["xmin"]) | (inventario["ymax"] <= inventario["ymin"]) | (inventario["xmin"] < 0) | (inventario["ymin"] < 0) | (inventario["xmax"] > inventario["largura"]) | (inventario["ymax"] > inventario["altura"])
caixa_pequena = ((inventario["xmax"] - inventario["xmin"]) < 10) | ((inventario["ymax"] - inventario["ymin"]) < 10)
for texto, mascara_problema in [("imagem com mais de um nodulo anotado (so o primeiro e usado)", varios_objetos), ("imagem sem nodulo anotado", sem_objeto), ("bbox fora da imagem ou de tamanho zero", caixa_invalida), ("bbox com lado menor que 10 pixels", caixa_pequena)]:
    if mascara_problema.sum() > 0:
        problemas.append({"verificacao": "4 anotacoes", "problema": texto, "n": int(mascara_problema.sum()), "total": len(inventario), "exemplo": inventario.loc[mascara_problema, "id_imagem"].iloc[0]})
inventario["area_bbox_relativa"] = (inventario["xmax"] - inventario["xmin"]) * (inventario["ymax"] - inventario["ymin"]) / (inventario["largura"] * inventario["altura"])
print("Area da bbox / area da imagem, por classe (mediana):", inventario.groupby("mal")["area_bbox_relativa"].median().round(4).to_dict())

# ---------- mosaicos ----------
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
