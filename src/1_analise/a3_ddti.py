# Etapa 1 do pipeline: analise da base DDTI como ela veio, antes de qualquer tratamento.
# Nada em data/raw e alterado. Mesmas quatro verificacoes das outras analises:
#   1. integridade e contagens -- XML x imagem, contagens contra o artigo, campos vazios
#   2. pacientes e duplicatas -- imagens por caso, imagens quase iguais entre casos
#   3. artefatos na imagem -- tamanho, cor, textos e calipers
#   4. anotacoes -- contornos validos, mais de um contorno por imagem
#
# Estrutura da base: um XML por caso (paciente) com os campos do laudo (lexico de Kwak) e
# uma ou mais marcas <mark>, cada uma com o numero da imagem (<image>) e o contorno em
# <svg>; as imagens sao <caso>_<imagem>.jpg.
#
# Saidas em data/interim/1_analise/ddti/: inventario.csv (uma linha por imagem),
# contornos.csv (uma linha por contorno), problemas.csv, pares_quase_iguais.csv e mosaicos.

import os
import re
import json
import hashlib
import numpy as np
import pandas as pd
import imagehash
import xml.etree.ElementTree as ET
from PIL import Image

PASTA = "data/raw/ddti/archive"
SAIDA = "data/interim/1_analise/ddti"
LIMIAR_COR = 30
LIMIAR_SATURADO = 250
DISTANCIA_QUASE_IGUAL = 4
# artigo (Pedraza et al., 2015): 299 pacientes; 466 nodulos com contorno (protocolo, secao 2)
DECLARADO = {"casos": 299}
CAMPOS_LAUDO = ["age", "sex", "composition", "echogenicity", "margins", "calcifications", "tirads"]

os.makedirs(SAIDA, exist_ok=True)
problemas = []

# ---------- 1. integridade: casos, campos do laudo e contornos ----------
arquivos = os.listdir(PASTA)
imagens_existentes = set(nome for nome in arquivos if nome.endswith(".jpg"))
casos = []
contornos = []
for nome_xml in sorted((nome for nome in arquivos if nome.endswith(".xml")), key=lambda n: int(n.replace(".xml", ""))):
    raiz = ET.parse(os.path.join(PASTA, nome_xml)).getroot()
    numero = nome_xml.replace(".xml", "")
    caso = {"caso": numero, "numero_no_xml": raiz.findtext("number"), "n_marcas": len(raiz.findall("mark"))}
    for campo in CAMPOS_LAUDO:
        caso[campo] = (raiz.findtext(campo) or "").strip()
    casos.append(caso)
    for marca in raiz.findall("mark"):
        numero_imagem = (marca.findtext("image") or "").strip()
        texto_svg = marca.findtext("svg") or "[]"
        truncado = False
        try:
            regioes = json.loads(texto_svg)
        except json.JSONDecodeError:
            # contorno cortado no meio do XML: recupera os pontos que sobraram
            pontos_restantes = re.findall(r'"x": (-?\d+), "y": (-?\d+)', texto_svg)
            regioes = [{"points": [{"x": int(x), "y": int(y)} for x, y in pontos_restantes], "regionType": "freehand"}]
            truncado = True
        for indice, regiao in enumerate(regioes):
            pontos = regiao.get("points", [])
            xs = [p["x"] for p in pontos]
            ys = [p["y"] for p in pontos]
            contornos.append({
                "caso": numero,
                "imagem": numero + "_" + numero_imagem + ".jpg",
                "regiao": indice,
                "n_regioes_na_imagem": len(regioes),
                "tipo": regiao.get("regionType"),
                "truncado_no_xml": truncado,
                "n_pontos": len(pontos),
                "xmin": min(xs) if xs else np.nan, "ymin": min(ys) if ys else np.nan,
                "xmax": max(xs) if xs else np.nan, "ymax": max(ys) if ys else np.nan,
            })
casos = pd.DataFrame(casos)
contornos = pd.DataFrame(contornos)
print("Casos (XML):", len(casos), "| imagens (JPG):", len(imagens_existentes), "| contornos:", len(contornos))
print("Marcas por caso:", casos["n_marcas"].value_counts().sort_index().to_dict())

if len(casos) != DECLARADO["casos"]:
    problemas.append({"verificacao": "1 integridade", "problema": "numero de casos (XML) diferente do numero de pacientes do artigo; confere com os casos que tem laudo?", "n": len(casos), "total": DECLARADO["casos"], "exemplo": ""})
numero_diferente = casos["numero_no_xml"] != casos["caso"]
if numero_diferente.sum() > 0:
    problemas.append({"verificacao": "1 integridade", "problema": "numero do caso dentro do XML diferente do nome do arquivo", "n": int(numero_diferente.sum()), "total": len(casos), "exemplo": casos.loc[numero_diferente, "caso"].iloc[0]})
# campos do laudo vazios
for campo in CAMPOS_LAUDO:
    vazio = casos[campo] == ""
    print("  campo", campo, "| vazio em", int(vazio.sum()), "de", len(casos), "| valores:", casos.loc[~vazio, campo].value_counts().head(8).to_dict())
    if vazio.sum() > 0:
        problemas.append({"verificacao": "1 integridade", "problema": "campo do laudo vazio: " + campo, "n": int(vazio.sum()), "total": len(casos), "exemplo": casos.loc[vazio, "caso"].iloc[0]})
sem_descritor = (casos[["composition", "echogenicity", "margins", "calcifications"]] == "").all(axis=1)
if sem_descritor.sum() > 0:
    problemas.append({"verificacao": "1 integridade", "problema": "caso sem nenhum descritor (composicao, ecogenicidade, margem e calcificacoes vazios): nao ensina o extrator", "n": int(sem_descritor.sum()), "total": len(casos), "exemplo": casos.loc[sem_descritor, "caso"].iloc[0]})
# imagens sem contorno e contornos sem imagem
com_contorno = set(contornos["imagem"])
sem_contorno = sorted(imagens_existentes - com_contorno)
sem_imagem = contornos[~contornos["imagem"].isin(imagens_existentes)]
for texto, n, exemplo in [("imagem sem contorno em nenhum XML", len(sem_contorno), sem_contorno[:1]), ("contorno que aponta para imagem inexistente", len(sem_imagem), list(sem_imagem["imagem"][:1]))]:
    if n > 0:
        problemas.append({"verificacao": "1 integridade", "problema": texto, "n": n, "total": len(imagens_existentes), "exemplo": str(exemplo)})
caso_da_imagem = set(nome.split("_")[0] for nome in imagens_existentes)
imagem_sem_xml = sorted(caso_da_imagem - set(casos["caso"]))
if len(imagem_sem_xml) > 0:
    problemas.append({"verificacao": "1 integridade", "problema": "imagem de caso que nao tem XML (sem laudo)", "n": len(imagem_sem_xml), "total": len(caso_da_imagem), "exemplo": str(imagem_sem_xml[:3])})

# ---------- 4. contornos ----------
for texto, mascara_problema in [
    ("contorno cortado no meio do XML (texto incompleto; pontos recuperados ate o corte)", contornos["truncado_no_xml"]),
    ("contorno com menos de 3 pontos", contornos["n_pontos"] < 3),
    ("imagem com mais de um contorno (mais de um nodulo; o laudo e um so por caso)", contornos["n_regioes_na_imagem"] > 1),
    ("contorno que nao e livre (regionType diferente de freehand)", contornos["tipo"] != "freehand"),
]:
    if mascara_problema.sum() > 0:
        problemas.append({"verificacao": "4 anotacoes", "problema": texto, "n": int(mascara_problema.sum()), "total": len(contornos), "exemplo": contornos.loc[mascara_problema, "imagem"].iloc[0]})
casos_varias_imagens = contornos.groupby("caso")["imagem"].nunique()
print("Imagens com contorno por caso:", casos_varias_imagens.value_counts().sort_index().to_dict())
problemas.append({"verificacao": "4 anotacoes", "problema": "caso com mais de uma imagem: o laudo vale para o caso, sem dizer se as imagens mostram o mesmo nodulo", "n": int((casos_varias_imagens > 1).sum()), "total": len(casos_varias_imagens), "exemplo": str(casos_varias_imagens[casos_varias_imagens > 1].index[:3].tolist())})

# ---------- 2 e 3. leitura das imagens (retoma de onde parou) ----------
caminho_medidas = os.path.join(SAIDA, "medidas_imagens.csv")
ja_medidas = set(pd.read_csv(caminho_medidas)["imagem"]) if os.path.exists(caminho_medidas) else set()
pendentes = sorted(imagens_existentes - ja_medidas)
print("Imagens ja medidas:", len(ja_medidas), "| a medir:", len(pendentes))
lote = []
for nome in pendentes:
    caminho = os.path.join(PASTA, nome)
    conteudo = open(caminho, "rb").read()
    imagem = Image.open(caminho)
    rgb = np.array(imagem.convert("RGB")).astype(int)
    cinza = np.array(imagem.convert("L"))
    lote.append({
        "imagem": nome,
        "md5": hashlib.md5(conteudo).hexdigest(),
        "phash": str(imagehash.phash(Image.fromarray(cinza))),
        "largura": cinza.shape[1],
        "altura": cinza.shape[0],
        "modo": imagem.mode,
        "fracao_colorida": float(((rgb.max(axis=2) - rgb.min(axis=2)) > LIMIAR_COR).mean()),
        "fracao_saturada": float((cinza >= LIMIAR_SATURADO).mean()),
        "brilho_medio": float(cinza.mean()),
    })
    if len(lote) == 50:
        pd.DataFrame(lote).to_csv(caminho_medidas, mode="a", header=not os.path.exists(caminho_medidas), index=False)
        lote = []
if len(lote) > 0:
    pd.DataFrame(lote).to_csv(caminho_medidas, mode="a", header=not os.path.exists(caminho_medidas), index=False)
inventario = pd.read_csv(caminho_medidas, dtype={"phash": str}).drop_duplicates("imagem")
inventario["caso"] = inventario["imagem"].str.split("_").str[0]
inventario["arquivo"] = (PASTA + "/" + inventario["imagem"])
inventario = inventario.merge(casos[["caso", "tirads", "composition", "echogenicity", "margins", "calcifications"]], on="caso", how="left")
inventario.to_csv(os.path.join(SAIDA, "inventario.csv"), index=False)
contornos = contornos.merge(inventario[["imagem", "largura", "altura"]], on="imagem", how="left")
fora = (contornos["xmin"] < 0) | (contornos["ymin"] < 0) | (contornos["xmax"] >= contornos["largura"]) | (contornos["ymax"] >= contornos["altura"])
if fora.sum() > 0:
    problemas.append({"verificacao": "4 anotacoes", "problema": "contorno com pontos fora da imagem (contorno truncado)", "n": int(fora.sum()), "total": len(contornos), "exemplo": contornos.loc[fora, "imagem"].iloc[0]})
contornos.to_csv(os.path.join(SAIDA, "contornos.csv"), index=False)

# ---------- 2. duplicatas ----------
grupos_md5 = inventario.groupby("md5")["caso"].agg(["size", "nunique"])
iguais = grupos_md5[grupos_md5["size"] > 1]
if len(iguais) > 0:
    problemas.append({"verificacao": "2 duplicatas", "problema": "arquivos identicos (mesmo md5)", "n": int(iguais["size"].sum()), "total": len(inventario), "exemplo": "grupos entre casos diferentes: " + str(int((iguais["nunique"] > 1).sum()))})
hashes = np.array([int(h, 16) for h in inventario["phash"]], dtype=np.uint64)
distancias = np.bitwise_count(hashes[:, None] ^ hashes[None, :])
pares = pd.DataFrame([(i, j, int(distancias[i, j])) for i, j in zip(*np.where(distancias <= DISTANCIA_QUASE_IGUAL)) if i < j], columns=["i", "j", "distancia"])
if len(pares) > 0:
    for lado in ["i", "j"]:
        pares["imagem_" + lado] = inventario["imagem"].values[pares[lado]]
        pares["caso_" + lado] = inventario["caso"].values[pares[lado]]
    pares.to_csv(os.path.join(SAIDA, "pares_quase_iguais.csv"), index=False)
    for texto, parte in [("pares quase iguais no mesmo caso (redundancia)", pares[pares["caso_i"] == pares["caso_j"]]), ("pares quase iguais entre casos DIFERENTES (mesmo paciente com outro numero?)", pares[pares["caso_i"] != pares["caso_j"]])]:
        if len(parte) > 0:
            problemas.append({"verificacao": "2 duplicatas", "problema": texto, "n": len(parte), "total": len(inventario), "exemplo": parte["imagem_i"].iloc[0] + " ~ " + parte["imagem_j"].iloc[0]})

# ---------- 3. artefatos ----------
print("Tamanhos de imagem (largura x altura):", (inventario["largura"].astype(str) + "x" + inventario["altura"].astype(str)).value_counts().head(10).to_dict())
for texto, mascara_problema in [
    ("imagem com mais de 1% de pixels coloridos (Doppler ou marcas coloridas)", inventario["fracao_colorida"] > 0.01),
    ("imagem com poucos pixels coloridos (marcas, textos ou calipers coloridos)", (inventario["fracao_colorida"] > 0) & (inventario["fracao_colorida"] <= 0.01)),
    ("imagem com mais de 0,2% de pixels quase brancos (textos, calipers, marcas)", inventario["fracao_saturada"] > 0.002),
]:
    if mascara_problema.sum() > 0:
        problemas.append({"verificacao": "3 artefatos", "problema": texto, "n": int(mascara_problema.sum()), "total": len(inventario), "exemplo": inventario.loc[mascara_problema, "imagem"].iloc[0]})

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
