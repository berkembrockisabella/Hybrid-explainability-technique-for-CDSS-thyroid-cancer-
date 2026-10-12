# Etapa 1 do pipeline: analise da base STN (Single Thyroid Nodule with TI-RADS) como ela
# veio, antes de qualquer tratamento. Nada em data/raw e alterado. Mesmas quatro
# verificacoes das outras analises:
#   1. integridade e contagens -- tabelas *_meta.csv x arquivos, contagens contra o
#      artigo, soma dos pontos ACR x score x nivel TR
#   2. pacientes e duplicatas -- amostras repetidas, imagens quase iguais entre amostras
#      e entre splits
#   3. artefatos na imagem -- tamanho, cor, textos e calipers na imagem ORIGINAL
#   4. anotacoes -- o contorno so existe desenhado sobre uma copia da imagem (-mark.png):
#      tamanho igual ao da original, quantidade e cor dos pixels alterados
#
# Saidas em data/interim/1_analise/stn/: inventario.csv (uma linha por vista),
# problemas.csv, pares_quase_iguais.csv e mosaicos. Retoma de onde parou se interrompido.

import os
import hashlib
import numpy as np
import pandas as pd
import imagehash
from PIL import Image

PASTA = "data/raw/stn/STN_v1/STN_v1"
SAIDA = "data/interim/1_analise/stn"
LIMIAR_COR = 30
LIMIAR_SATURADO = 250
DISTANCIA_QUASE_IGUAL = 4
# artigo (Yu et al., 2026): 600 nodulos, um por paciente, split por paciente 10:1:1
DECLARADO = {"nodulos": 600}
DESCRITORES = ["ti-rads_composition", "ti-rads_echogenicity", "ti-rads_shape", "ti-rads_margin", "ti-rads_echogenicfoci"]

os.makedirs(SAIDA, exist_ok=True)
problemas = []

# ---------- 1. integridade e contagens ----------
tabelas = []
for split in ["train", "valid", "test"]:
    tabela = pd.read_csv(os.path.join(PASTA, split + "_meta.csv"), encoding="utf-8-sig")
    tabela["split"] = split
    tabelas.append(tabela)
meta = pd.concat(tabelas, ignore_index=True)
print("Amostras:", len(meta), "| por split:", meta["split"].value_counts().to_dict())
if len(meta) != DECLARADO["nodulos"]:
    problemas.append({"verificacao": "1 integridade", "problema": "numero de nodulos diferente do artigo", "n": len(meta), "total": DECLARADO["nodulos"], "exemplo": ""})
repetidas = meta["sample_id"].duplicated(keep=False)
if repetidas.sum() > 0:
    problemas.append({"verificacao": "1 integridade", "problema": "sample_id repetido", "n": int(repetidas.sum()), "total": len(meta), "exemplo": meta.loc[repetidas, "sample_id"].iloc[0]})
# o artigo diz um nodulo por paciente; um sample_id com "/" (ex.: s40046/Nodule_2) indica
# um segundo nodulo do mesmo paciente
segundo_nodulo = meta["sample_id"].str.contains("/")
if segundo_nodulo.sum() > 0:
    problemas.append({"verificacao": "2 pacientes", "problema": "amostra que parece segundo nodulo de um paciente (contradiz um nodulo por paciente)", "n": int(segundo_nodulo.sum()), "total": len(meta), "exemplo": meta.loc[segundo_nodulo, "sample_id"].iloc[0]})
# soma dos pontos ACR x score x nivel TR (quadro do ACR: 0 TR1, 2 TR2, 3 TR3, 4-6 TR4, >= 7 TR5)
meta["soma_pontos"] = meta[DESCRITORES].sum(axis=1)
meta["nivel_pela_soma"] = pd.cut(meta["soma_pontos"], bins=[-1, 1, 2, 3, 6, 100], labels=[1, 2, 3, 4, 5]).astype(int)
for texto, mascara_problema in [
    ("soma dos cinco descritores diferente do score", meta["soma_pontos"] != meta["score"]),
    ("nivel TR diferente do nivel dado pela soma dos pontos", meta["nivel_pela_soma"] != meta["ti-rads_level"]),
    ("descritor ausente", meta[DESCRITORES].isna().any(axis=1)),
]:
    if mascara_problema.sum() > 0:
        problemas.append({"verificacao": "1 integridade", "problema": texto, "n": int(mascara_problema.sum()), "total": len(meta), "exemplo": meta.loc[mascara_problema, "sample_id"].iloc[0]})
print("Nivel TR por split:")
print(pd.crosstab(meta["split"], meta["ti-rads_level"]))
problemas.append({"verificacao": "1 integridade", "problema": "amostra balanceada por nivel TR (cerca de 120 por nivel): distribuicao diferente da pratica clinica, com excesso de TR1 (cistico/anecoico)", "n": int((meta["ti-rads_level"] == 1).sum()), "total": len(meta), "exemplo": str(meta["ti-rads_level"].value_counts().sort_index().to_dict())})
for descritor in DESCRITORES:
    print("  ", descritor, meta[descritor].value_counts().sort_index().to_dict())
problemas.append({"verificacao": "1 integridade", "problema": "focos ecogenicos dados so como soma de pontos: soma 3 pode ser puntiforme OU macro + periferica", "n": int((meta["ti-rads_echogenicfoci"] == 3).sum()), "total": len(meta), "exemplo": "soma 3"})

# uma linha por vista (longitudinal e transversal), com a imagem original e a marcada
linhas = []
for _, row in meta.iterrows():
    for vista, coluna_imagem, coluna_marcada in [("long", "img_long", "ov_long"), ("trans", "img_trans", "ov_trans")]:
        linhas.append({
            "sample_id": row["sample_id"],
            "split": row["split"],
            "vista": vista,
            "id_vista": row["sample_id"].replace("/", "_") + "_" + vista,
            "arquivo": os.path.join(PASTA, str(row[coluna_imagem])).replace("\\", "/"),
            "marcada": os.path.join(PASTA, str(row[coluna_marcada])).replace("\\", "/"),
            "ti-rads_level": row["ti-rads_level"],
        })
inventario = pd.DataFrame(linhas)
existentes = set()
for split in ["train", "valid", "test"]:
    for raiz, _, nomes in os.walk(os.path.join(PASTA, split)):
        existentes.update(os.path.join(raiz, nome).replace("\\", "/") for nome in nomes)
for coluna, texto in [("arquivo", "imagem original listada sem arquivo"), ("marcada", "imagem com contorno listada sem arquivo")]:
    faltando = ~inventario[coluna].isin(existentes)
    if faltando.sum() > 0:
        problemas.append({"verificacao": "1 integridade", "problema": texto, "n": int(faltando.sum()), "total": len(inventario), "exemplo": inventario.loc[faltando, "id_vista"].iloc[0]})

# ---------- 2, 3 e 4. leitura das imagens (retoma de onde parou) ----------
caminho_medidas = os.path.join(SAIDA, "medidas_imagens.csv")
ja_medidas = set(pd.read_csv(caminho_medidas)["id_vista"]) if os.path.exists(caminho_medidas) else set()
pendentes = inventario[~inventario["id_vista"].isin(ja_medidas) & inventario["arquivo"].isin(existentes)]
print("Vistas ja medidas:", len(ja_medidas), "| a medir:", len(pendentes))
lote = []
for _, row in pendentes.iterrows():
    conteudo = open(row["arquivo"], "rb").read()
    imagem = Image.open(row["arquivo"])
    rgb = np.array(imagem.convert("RGB")).astype(int)
    cinza = np.array(imagem.convert("L"))
    medida = {
        "id_vista": row["id_vista"],
        "md5": hashlib.md5(conteudo).hexdigest(),
        "phash": str(imagehash.phash(Image.fromarray(cinza))),
        "largura": cinza.shape[1],
        "altura": cinza.shape[0],
        "modo": imagem.mode,
        "fracao_colorida": float(((rgb.max(axis=2) - rgb.min(axis=2)) > LIMIAR_COR).mean()),
        "fracao_saturada": float((cinza >= LIMIAR_SATURADO).mean()),
        "brilho_medio": float(cinza.mean()),
    }
    # contorno: pixels que mudam entre a imagem marcada e a original
    if row["marcada"] in existentes:
        marcada = np.array(Image.open(row["marcada"]).convert("RGB")).astype(int)
        medida["marcada_mesmo_tamanho"] = marcada.shape == rgb.shape
        if marcada.shape == rgb.shape:
            mudou = np.abs(marcada - rgb).max(axis=2) > 40
            medida["pixels_contorno"] = int(mudou.sum())
            if mudou.sum() > 0:
                cor = marcada[mudou].mean(axis=0)
                # cor dominante do contorno (o artigo nao fala de cor; ha azul, vermelho e branco)
                medida["cor_contorno"] = "branco" if cor.min() > 180 else ["vermelho", "verde", "azul"][int(np.argmax(cor))]
                ys, xs = np.nonzero(mudou)
                medida["largura_contorno"] = int(xs.max() - xs.min())
                medida["altura_contorno"] = int(ys.max() - ys.min())
    lote.append(medida)
    if len(lote) == 50:
        pd.DataFrame(lote).to_csv(caminho_medidas, mode="a", header=not os.path.exists(caminho_medidas), index=False)
        lote = []
if len(lote) > 0:
    pd.DataFrame(lote).to_csv(caminho_medidas, mode="a", header=not os.path.exists(caminho_medidas), index=False)
inventario = inventario.merge(pd.read_csv(caminho_medidas, dtype={"phash": str}).drop_duplicates("id_vista"), on="id_vista", how="left")
inventario.to_csv(os.path.join(SAIDA, "inventario.csv"), index=False)

# ---------- 2. duplicatas ----------
grupos_md5 = inventario.groupby("md5")["sample_id"].agg(["size", "nunique"])
iguais = grupos_md5[grupos_md5["size"] > 1]
if len(iguais) > 0:
    problemas.append({"verificacao": "2 duplicatas", "problema": "arquivos identicos (mesmo md5)", "n": int(iguais["size"].sum()), "total": len(inventario), "exemplo": "grupos entre amostras diferentes: " + str(int((iguais["nunique"] > 1).sum()))})
hashes = np.array([int(h, 16) if isinstance(h, str) else 0 for h in inventario["phash"]], dtype=np.uint64)
distancias = np.bitwise_count(hashes[:, None] ^ hashes[None, :])
pares = pd.DataFrame([(i, j, int(distancias[i, j])) for i, j in zip(*np.where(distancias <= DISTANCIA_QUASE_IGUAL)) if i < j], columns=["i", "j", "distancia"])
if len(pares) > 0:
    for lado in ["i", "j"]:
        pares["vista_" + lado] = inventario["id_vista"].values[pares[lado]]
        pares["amostra_" + lado] = inventario["sample_id"].values[pares[lado]]
        pares["split_" + lado] = inventario["split"].values[pares[lado]]
    pares.to_csv(os.path.join(SAIDA, "pares_quase_iguais.csv"), index=False)
    for texto, parte in [
        ("vistas longitudinal e transversal quase iguais na mesma amostra (as duas vistas podem ser a mesma imagem)", pares[pares["amostra_i"] == pares["amostra_j"]]),
        ("pares quase iguais entre amostras DIFERENTES (mesmo paciente em duas amostras?)", pares[pares["amostra_i"] != pares["amostra_j"]]),
        ("pares quase iguais em splits diferentes (vazamento)", pares[pares["split_i"] != pares["split_j"]]),
    ]:
        if len(parte) > 0:
            problemas.append({"verificacao": "2 duplicatas", "problema": texto, "n": len(parte), "total": len(inventario), "exemplo": parte["vista_i"].iloc[0] + " ~ " + parte["vista_j"].iloc[0]})

# ---------- 3. artefatos ----------
print("Tamanhos de imagem (largura x altura), 10 mais comuns:")
print((inventario["largura"].astype(str) + "x" + inventario["altura"].astype(str)).value_counts().head(10))
for texto, mascara_problema in [
    ("imagem original com mais de 1% de pixels coloridos (Doppler ou marcas coloridas)", inventario["fracao_colorida"] > 0.01),
    ("imagem original com poucos pixels coloridos (marcas, textos ou calipers coloridos)", (inventario["fracao_colorida"] > 0) & (inventario["fracao_colorida"] <= 0.01)),
    ("imagem original com mais de 0,2% de pixels quase brancos (textos, calipers, marcas)", inventario["fracao_saturada"] > 0.002),
]:
    if mascara_problema.sum() > 0:
        problemas.append({"verificacao": "3 artefatos", "problema": texto, "n": int(mascara_problema.sum()), "total": len(inventario), "exemplo": inventario.loc[mascara_problema, "id_vista"].iloc[0]})

# ---------- 4. contornos ----------
print("Cor do contorno:", inventario["cor_contorno"].value_counts(dropna=False).to_dict())
for texto, mascara_problema in [
    ("imagem marcada com tamanho diferente da original (outro enquadramento)", inventario["marcada_mesmo_tamanho"] == False),
    ("imagem marcada sem nenhum pixel alterado (sem contorno)", inventario["pixels_contorno"] == 0),
    ("contorno em cores diferentes entre amostras (azul, vermelho, branco): a extracao da mascara precisa tratar as tres", inventario["cor_contorno"].notna()),
]:
    if mascara_problema.sum() > 0:
        problemas.append({"verificacao": "4 anotacoes", "problema": texto, "n": int(mascara_problema.sum()), "total": len(inventario), "exemplo": inventario.loc[mascara_problema, "id_vista"].iloc[0]})
# contorno grande demais (mais da metade da imagem): marca que nao e o nodulo (texto, regua)
grande = (inventario["largura_contorno"] > 0.5 * inventario["largura"]) | (inventario["altura_contorno"] > 0.5 * inventario["altura"])
if grande.sum() > 0:
    problemas.append({"verificacao": "4 anotacoes", "problema": "pixels alterados ocupam mais da metade da imagem (marca alem do contorno do nodulo)", "n": int(grande.sum()), "total": len(inventario), "exemplo": inventario.loc[grande, "id_vista"].iloc[0]})

# ---------- mosaicos ----------
for nome, selecao, coluna in [("aleatorias", inventario.sample(24, random_state=42), "arquivo"), ("marcadas_aleatorias", inventario.sample(24, random_state=7), "marcada"), ("mais_saturadas", inventario.nlargest(24, "fracao_saturada"), "arquivo")]:
    mosaico = Image.new("RGB", (6 * 200, 4 * 200))
    for posicao, (_, row) in enumerate(selecao.iterrows()):
        miniatura = Image.open(row[coluna]).convert("RGB")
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
