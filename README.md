# Explicação neuro-simbólica de uma rede profunda para nódulos de tireoide no ultrassom

Uma rede profunda (USFM com ajuste fino parcial + MLP) classifica imagens de ultrassom de nódulos tireoidianos como benignos ou malignos. O SHAP por região mostra onde a rede se apoiou na imagem. O ∂ILP liga essa informação ao conhecimento clínico do domínio (ACR TI-RADS e `thyroid_clean`) e à classificação ACR do nódulo, e induz regras que explicam a decisão da rede.

O desenho completo, com o motivo de cada decisão, está no log do projeto (Parte I, definido em 26 e 27/10/2026). Os scripts e documentos dos desenhos anteriores ficam no histórico do Git, no branch `backup-historico`; os dados e modelos desses desenhos foram apagados em 30/10/2026.

## Pipeline

| Etapa | Pasta | O que faz | Situação |
|---|---|---|---|
| 1. Pré-processamento | `src/1_preprocessamento/` | rótulo (`conclusion` no ThyroidXL, XML no TN5000, CSV na TN3K), nódulo = paciente no ThyroidXL, inpainting dos calipers (TN5000; na TN3K as marcas ficam), MedSAM, recorte com margem de 30%, percentis 1 e 99, 224 × 224; divisões do ThyroidXL | revista em 11/11/2026; a rodar |
| 2. Modelo de deep learning | `src/2_modelo/` | caixa-preta: USFM com ajuste fino parcial (últimos 4 de 12 blocos) + MLP de 128 neurônios classifica a imagem; comparação com caixas-brancas (regressão logística, árvore, RIPPER) sobre radiômica, com a MLP radiômica como controle descritivo | revista em 11/11/2026; a rodar |
| 3. SHAP por região | `src/3_shap/` | regiões interior, borda e entorno no recorte de 224; Shapley exato com 3 jogadores sobre o logito da rede; fidelidade do SHAP por remoção e por deletion | revista em 17/11/2026; a rodar |
| 4. Conhecimento de fundo | `src/4_conhecimento/` | mundo com 9 predicados: atenção da rede `rel_alta/media/baixa(N, R)`, regiões `conteudo/contorno/vizinhanca(R)`, suspeita clínica `suspeita_alta/moderada/baixa(N)`; tabela de leitura (ACR e `thyroid_clean`) fora do mundo; condições só atenção, só especialista e completo | revista em 17/11/2026; a rodar |
| 5. Indução | `src/5_inducao/` | DILP-Core, alvo `maligno(X)` = decisão da rede, induzido na validação; grupos com rótulo fracionário e peso; 5 sementes | script novo em 17/11/2026; a rodar |
| 6. Avaliação | `src/6_avaliacao/` | fidelidade das regras à rede no teste e nos nódulos em que a rede discorda do radiologista | script novo em 17/11/2026; a rodar |

## Bases

| Base | Papel |
|---|---|
| ThyroidXL | treino, validação e teste do modelo; nível TR dos especialistas como fato do nódulo |
| TN5000 | só treino do modelo |
| TN3K | só treino do modelo (desde 18/11/2026; marcas de medida não removidas) |
| `thyroid_clean` | relevância clínica de cada região (razão de risco) |
| ACR TI-RADS (`docs/referencias/acr_tirads/`) | onde cada característica é avaliada |

Divisão: 10 divisões do ThyroidXL por paciente, 60/20/20, estratificadas pela classe, em `data/processed/1_preprocessamento/divisoes.csv` (`d1_divisoes.py`, que reproduz as divisões usadas desde 15/10/2026; o TN5000 entra inteiro no treino).

## Como rodar

Da raiz do repositório:

```
# etapa 1
python src/1_preprocessamento/01_baixar_thyroidxl.py
python src/1_preprocessamento/p1_thyroidxl.py
python src/1_preprocessamento/p2_tn5000.py
python src/1_preprocessamento/p3_tn3k.py
python src/1_preprocessamento/p6_juntar.py
python src/1_preprocessamento/m1_mascaras_medsam.py   # GPU
python src/1_preprocessamento/m2_recortes.py
python src/1_preprocessamento/d1_divisoes.py
# etapa 2
python src/2_modelo/s3_ajuste_fino.py  # GPU; ajuste fino parcial, ~45 min por divisao
python src/2_modelo/s5_radiomica.py    # CPU; PyRadiomics pelo GitHub -- no Windows nao compila, roda na VM Linux
python src/2_modelo/s6_comparacao_radiomica.py  # CPU; o RIPPER e a parte lenta
# etapa 3
python src/3_shap/s4_regioes.py
python src/3_shap/s5_shap_regioes.py    # GPU; SHAP por regiao e fidelidade do SHAP
# etapa 4
python src/4_conhecimento/c1_relevancia_clinica.py
python src/4_conhecimento/c2_mundo.py
# etapa 5 (ambiente do dILP, com TensorFlow): piloto na divisao 0 antes das 10
python src/5_inducao/i1_inducao.py
# etapa 6
python src/6_avaliacao/v1_fidelidade.py
```

## Pastas

| Pasta | Conteúdo |
|---|---|
| `data/raw/` | ThyroidXL, TN5000 e `thyroid_clean` (fora do Git) |
| `data/interim/` | saídas da etapa 1 (análise, pré-processamento, máscaras e recortes) e as regiões da etapa 3 |
| `data/processed/<etapa>/` | saídas de cada etapa |
| `models/` | pesos pré-treinados do USFM e do MedSAM; MLP de cada divisão em `models/2_modelo/` |
| `third_party/` | USFM e DILP-Core (repositórios próprios) |
| `docs/` | log do repositório, artigos (os das bases que saíram do pipeline em `docs/artigos/fora_do_pipeline/`) e o quadro do ACR TI-RADS |
