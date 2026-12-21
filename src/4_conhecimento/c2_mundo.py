# Etapa 4 do pipeline, parte 2: conhecimento de fundo do dILP -- o mundo em que as regras sao induzidas.
# Desenho de 11/11/2026: 9 predicados, nenhum duplicado (com o DILP-Core as clausulas so tem variaveis, entao
# dois predicados verdadeiros para as mesmas constantes sao o mesmo predicado com nomes diferentes).
#
#   atencao da rede   rel_alta/rel_media/rel_baixa(G, R) -- ordem das regioes pelo |SHAP| (s5_shap_regioes.py);
#                     do nodulo
#   regioes           conteudo(interior), contorno(borda), vizinhanca(entorno) -- da nome a cada regiao pelo que
#                     se avalia nela (ACR); fixo. O significado clinico completo fica na tabela de leitura (c1)
#   suspeita clinica  suspeita_alta(G) TR5, suspeita_moderada(G) TR4, suspeita_baixa(G) TR1 a TR3 -- nivel TR
#                     do ThyroidXL, nos termos do ACR (altamente, moderadamente, levemente ou nao suspeito); do
#                     nodulo; nodulo sem nivel TR fica sem o fato (nao ha nenhum hoje)
#   alvo              maligno(G) = decisao da rede; fica fora do mundo, so como exemplo (nunca o rotulo verdadeiro)
#
# Condicoes: a comparacao entre elas mede o que cada parte acrescenta
#   atencao       atencao da rede e regioes (as regioes so tem sentido com o SHAP)
#   especialista  suspeita clinica
#   completo      as tres partes
#
# Grupos (14/10/2026): nodulos com os mesmos fatos viram uma constante G, por divisao e condicao -- o DILP-Core
# guarda um valor para cada combinacao de constantes, e com um nodulo por constante nao caberia na memoria.
# O grupo junta validacao e teste: a regra so depende dos fatos, entao vale para os dois.
#   peso_validacao  numero de nodulos da validacao no grupo (peso do exemplo na inducao)
#   alvo_validacao  fracao desses nodulos que a rede chama de maligno (rotulo do exemplo)
#
# Nodulos em que a rede discorda do radiologista: rede maligno sem suspeita alta, ou rede benigno com suspeita
# alta (TR5) -- e onde o nivel TR sozinho nao explica a rede (30/10/2026).
#
# Roda sem GPU. Antes: s5_shap_regioes.py. Saidas em data/processed/4_conhecimento/: fatos_fixos.csv,
# grupos.csv (uma linha por grupo, condicao e divisao) e nodulos.csv (nodulo -> grupo).

import os
import pandas as pd

SHAP = "data/processed/3_shap/shap_regioes.csv"
THYROIDXL = "data/interim/2_preprocessamento/thyroidxl.csv"
PASTA_SAIDA = "data/processed/4_conhecimento"
REGIOES = {"interior": "conteudo", "borda": "contorno", "entorno": "vizinhanca"}
NIVEIS = ["alta", "media", "baixa"]
# nivel TR -> suspeita clinica (termos do ACR TI-RADS)
SUSPEITA = {5: "alta", 4: "moderada", 3: "baixa", 2: "baixa", 1: "baixa"}
# condicao -> (usa o SHAP, usa o nivel TR)
CONDICOES = {
    "atencao": (True, False),
    "especialista": (False, True),
    "completo": (True, True),
}

os.makedirs(PASTA_SAIDA, exist_ok=True)

# ---------- fatos fixos ----------
fatos_fixos = pd.DataFrame([{"predicado": predicado, "arg1": regiao} for regiao, predicado in REGIOES.items()])
fatos_fixos.to_csv(os.path.join(PASTA_SAIDA, "fatos_fixos.csv"), index=False)

# ---------- fatos do nodulo ----------
shap = pd.read_csv(SHAP)
tr = pd.read_csv(THYROIDXL, low_memory=False)[["id_nodulo", "tirads_informado"]].drop_duplicates("id_nodulo")
# nivel TR como numero de 1 a 5 (a coluna pode vir como texto)
tr["tr"] = pd.to_numeric(tr["tirads_informado"].astype(str).str.extract(r"(\d)")[0])
dados = shap.merge(tr[["id_nodulo", "tr"]], on="id_nodulo", how="left")
dados["suspeita"] = dados["tr"].map(SUSPEITA)
dados["discorda_radiologista"] = ((dados["suspeita"] == "alta").astype(int) != dados["maligno_mlp"]).astype(int)
print("Nodulos sem nivel TR:", int(dados["tr"].isna().sum()))

linhas_grupos = []
linhas_nodulos = []
for repeticao, divisao in dados.groupby("repeticao"):
    for condicao, (usa_shap, usa_tr) in CONDICOES.items():
        # fatos do nodulo nesta condicao, com G no lugar do nodulo -- a chave do grupo e o texto dos fatos
        textos = []
        for _, row in divisao.iterrows():
            fatos = []
            if usa_shap:
                for nivel in NIVEIS:
                    fatos.append("rel_" + nivel + "(G," + row["regiao_" + nivel] + ")")
            if usa_tr and isinstance(row["suspeita"], str):
                fatos.append("suspeita_" + row["suspeita"] + "(G)")
            textos.append(";".join(fatos))
        divisao = divisao.assign(fatos=textos)
        codigos = {texto: "g" + str(i) for i, texto in enumerate(sorted(divisao["fatos"].unique()))}
        divisao = divisao.assign(grupo=divisao["fatos"].map(codigos))
        for _, row in divisao.iterrows():
            linhas_nodulos.append({"repeticao": repeticao, "condicao": condicao, "id_nodulo": row["id_nodulo"], "conjunto": row["conjunto"],
                "grupo": row["grupo"], "maligno_mlp": row["maligno_mlp"], "discorda_radiologista": row["discorda_radiologista"]})
        for grupo, nodulos in divisao.groupby("grupo"):
            validacao = nodulos[nodulos["conjunto"] == "validacao"]
            linhas_grupos.append({"repeticao": repeticao, "condicao": condicao, "grupo": grupo, "fatos": nodulos["fatos"].iloc[0],
                "peso_validacao": len(validacao), "alvo_validacao": validacao["maligno_mlp"].mean() if len(validacao) > 0 else 0.0,
                "n_teste": int((nodulos["conjunto"] == "teste").sum())})

grupos = pd.DataFrame(linhas_grupos)
grupos.to_csv(os.path.join(PASTA_SAIDA, "grupos.csv"), index=False)
nodulos = pd.DataFrame(linhas_nodulos)
nodulos.to_csv(os.path.join(PASTA_SAIDA, "nodulos.csv"), index=False)

print("Fatos fixos:")
print(fatos_fixos.to_string(index=False))
print("Grupos por divisao (media):")
print(grupos.groupby(["condicao", "repeticao"]).size().groupby("condicao").mean())
print("Nodulos de teste em que a rede discorda do radiologista (media por divisao):",
    round(nodulos[(nodulos["condicao"] == "completo") & (nodulos["conjunto"] == "teste")].groupby("repeticao")["discorda_radiologista"].sum().mean(), 1))
print("Mundos montados para", grupos["repeticao"].nunique(), "divisoes x", len(CONDICOES), "condicoes.")
print("Salvo em:", PASTA_SAIDA)
