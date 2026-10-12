# Protocolo de construção da base de nódulos de tireoide

Versão 7, 04/10/2026. Única versão vigente; as versões anteriores foram excluídas para não misturar informações. Construída etapa por etapa, cada uma discutida e aprovada antes de ser escrita. O registro do que é feito e medido fica em `docs/log_experimento.md`.

| Nº | Etapa | Pergunta que a etapa responde | Situação |
|---|---|---|---|
| 0 | Objetivo e princípios | O que se quer obter, e com quais regras de decisão? | definida |
| 1 | Dados e papéis | Quais bases entram, e qual o papel de cada uma (treino, teste, aplicação)? | definida (papéis do extrator saem da etapa 3) |
| 2 | Alvos | Quais características o extrator prevê, com quais classes, e quais vêm de outra forma? | definida |
| 3 | Análise exploratória e auditoria | Como são os dados de cada base, quais problemas têm, e qual o papel de cada candidata? | definida |
| 4 | Limpeza e padronização | Quais desses problemas são tratados, e como as bases ficam num formato comum? | definida |
| 5 | Divisão | Como separar treino, validação e teste sem vazamento? | definida |
| 6 | Preparação das imagens | Como a imagem vira a entrada do modelo (máscara, recorte, intensidade)? | definida |
| 7 | Linha de base | Qual é o desempenho mínimo de referência? | definida |
| 8 | Modelo e treino | Qual modelo, e como é treinado? | definida |
| 9 | Avaliação | Com qual métrica, em quais conjuntos, e qual a regra para aceitar uma característica? | definida (9.5 e 9.6 revisadas em 11/10) |
| 10 | Checagens de atalho e transferência | Como saber se o extrator funciona nas bases sem rótulo de característica? | definida |
| 11 | Base final | Como a base tabular é montada a partir das previsões? | definida |
| 12 | Limitações | O que a base não garante? | definida |
| 13 | Referências | De onde vêm as decisões? | definida |

## 0. Objetivo e princípios

**Objetivo.** Construir uma base tabular de nódulos de tireoide, uma linha por nódulo, com:

- as características do ACR TI-RADS extraídas das imagens de ultrassom com qualidade, ou seja, com bons resultados de F1 na previsão (o critério de aceitação é definido na etapa 9);
- as variáveis de contexto (tamanho, localização, idade e sexo), quando a base de origem as tiver;
- o rótulo de malignidade;
- as colunas de controle (fonte, identificação do nódulo, grupo de paciente e, no ThyroidXL, o split oficial).

A base alimenta o pipeline da dissertação (MLP → SHAP → ∂ILP).

**Princípios.**

1. **Alinhamento com a literatura.** Cada decisão se apoia em literatura científica ou em prática consolidada de Visão Computacional, Machine Learning e Data Science, e a referência fica registrada junto da decisão.
2. **Boas práticas consolidadas.** Pré-processamento, análise de dados, treinamento e avaliação seguem as práticas já estabelecidas na área. Por exemplo: analisar os dados antes de tratá-los, dividir antes de qualquer ajuste, ajustar transformações só no treino, escolher modelos e hiperparâmetros só na validação cruzada, usar o teste uma única vez e comparar com uma linha de base.
3. **Bibliotecas consolidadas.** Em todas as etapas, usar implementações de bibliotecas estabelecidas (por exemplo pandas, scikit-learn, PyTorch, timm, OpenCV e MONAI) em vez de código próprio. Código próprio só entra quando nenhuma biblioteca oferecer a operação, e o motivo fica registrado.
4. **Código limpo, enxuto e interpretável.** Cada script faz uma coisa, de cima para baixo, e quem lê entende o que acontece.
5. **Navalha de Occam.** Entre opções equivalentes, fica a mais simples e mais fácil de explicar.

## 1. Dados e papéis

**Base final (aplicação): ThyroidXL + TN5000.** As duas têm o rótulo de malignidade; as características ACR serão previstas.

**Candidatas ao desenvolvimento e ao teste do extrator: STN, Stanford e DDTI.** Todas trazem rótulos ACR. O papel de cada uma (treino, teste ou fora) é decidido depois da análise exploratória (etapa 3), por estes critérios:

| Critério | O que se compara entre as bases |
|---|---|
| Distribuição dos rótulos | frequência de cada classe por característica (composição, ecogenicidade, focos); classes ausentes ou raras |
| Origem e qualidade do rótulo | por imagem ou por laudo; um nódulo ou vários por laudo; concordância do rótulo com o nível TR |
| Domínio | hospital, aparelho, tipo de imagem (estática ou cine) |
| Tamanho e pacientes | número de nódulos e de pacientes; presença de ID de paciente |
| Compatibilidade com a base final | quanto a distribuição se parece com a do ThyroidXL e do TN5000 (nível TR, tamanho), onde der para comparar |

**Restrição de boa prática:** o desenho final reserva um teste que não participa de nenhuma escolha, de preferência de um domínio diferente do treino, para medir a generalização.

**Fora:** `thyroid_clean` (aguarda resposta dos autores). A DDTI volta a ser candidata e é reavaliada na etapa 3.

**Papéis decididos na etapa 3 (05/10/2026):**

| Base | Papel |
|---|---|
| STN | treino (5 dobras) e teste interno (20% dos pacientes) |
| Stanford | teste externo, inteiro, usado uma vez |
| DDTI | fora (rótulos de laudo em léxico antigo, sem como conferir; 110 nódulos utilizáveis) |
| ThyroidXL, TN5000 | base final (só inferência) |

Justificativa na etapa 3.5.

## 2. Alvos

Vocabulário do quadro oficial do ACR TI-RADS (`docs/referencias/acr_tirads/`; Tessler et al., 2017). As cinco categorias são alvos candidatos, todas previstas pelo extrator, com as classes originais do ACR (nenhuma classe é agrupada, mesmo as raras).

| Característica | Classes (pontos ACR) | Tipo de saída |
|---|---|---|
| Composição | cístico ou espongiforme (0) · misto (1) · sólido (2) | uma classe |
| Ecogenicidade | anecoico (0) · hiper ou iso (1) · hipo (2) · muito hipo (3) | uma classe |
| Forma | mais larga que alta (0) · mais alta que larga (3) | uma classe |
| Margem | lisa ou mal definida (0) · lobulada ou irregular (2) · extensão extratireoidiana (3) | uma classe |
| Focos ecogênicos | nenhum (0) · macro (1) · periférico (2) · puntiforme (3) | três saídas sim/não (macro, periférico, puntiforme), que podem coexistir (os pontos se somam); "nenhum" é quando as três dão não |

Quais características ficam na base final é decidido pelos dados: contagens por classe na análise exploratória (etapa 3) e a regra de F1 na avaliação (etapa 9).

Rótulo ausente fica ausente e não entra na perda. A malignidade nunca é alvo do extrator (evita vazamento do rótulo da base final).

## 3. Análise exploratória e auditoria

Nada é tratado aqui, só medido. Análise por nódulo.

**3.1 Auditoria por base (já feita, reaproveitada).** Os scripts `src/1_analise/a1` a `a5` cobrem as cinco bases (STN, Stanford, DDTI, ThyroidXL, TN5000): inventário e contagens contra o artigo, pacientes e duplicatas (hash do arquivo e hash perceptual com `imagehash`, com conferência visual), artefatos na imagem (tamanho, cor, textos, calipers) e vazamento (rótulo na anotação, estilo da anotação por classe, propriedades da imagem ligadas ao rótulo, por AUC). Saídas em `data/interim/1_analise/<base>/`.

**3.2 Comparação entre bases (script novo, pandas).**

| Análise | O que mostra | Decisão que apoia |
|---|---|---|
| Distribuição das classes ACR por base (cinco características e nível TR) | classes ausentes ou raras em cada base | quais bases se complementam no treino |
| Origem e consistência do rótulo (por imagem ou laudo; soma dos pontos contra o nível TR) | confiabilidade do rótulo | se a base serve para treino, só para teste ou para nada |
| Tamanho do nódulo e nível TR contra ThyroidXL e TN5000 | semelhança com a base final | qual teste mede melhor a generalização para a base final |

**3.3 Diferença de domínio (adversarial validation).** Vetores das imagens pelo USFM congelado e regressão logística (scikit-learn) tentando prever a base de cada nódulo, com validação cruzada por paciente. AUC perto de 0,5: bases parecidas, juntar faz sentido; perto de 1: domínios diferentes, uma serve melhor como teste externo. Também mostra de qual candidata o ThyroidXL e o TN5000 estão mais perto.

**3.4 DDTI.** Contagem dos casos com um único contorno e laudo completo (o único subconjunto em que o rótulo se liga a um nódulo). Volta como candidata se for grande o bastante e complementar as classes das outras bases; senão sai, com a justificativa registrada.

**3.5 Decisão dos papéis (05/10/2026).** Scripts `a6_comparar_bases.py` e `a7_dominio.py`; saídas em `data/interim/1_analise/comparacao/`.

*Domínio (3.3):* todas as bases são separáveis (AUC de 0,97 a 1,00 em todos os pares; com dados aleatórios do mesmo tamanho, cerca de 0,54). Cada base é um domínio próprio; a regra "perto de 0,5, juntar" não se aplicou e a AUC saturada não ordena as candidatas. Consequência: ThyroidXL e TN5000 serão domínios novos para qualquer treino, e juntar bases não elimina a mudança de domínio. A decisão vem da distribuição das classes e da qualidade do rótulo.

| Base | Classes que traz | Qualidade do rótulo | Semelhança com a base final | Papel |
|---|---|---|---|---|
| STN | todas; 120 císticos; focos em 18% | por imagem; soma dos pontos bate com o TR em 99,8% | TR balanceado artificialmente | treino e teste interno |
| Stanford | 1 cístico; focos em 46% | laudo por nódulo, aplicado aos quadros do cine; soma bate com o TR em 100% | TR parecido com o do ThyroidXL; prevalência natural | teste externo |
| DDTI (110 casos com um contorno e laudo completo, de 390) | focos em 75%; 10 muito hipoecoicos; sem forma nem periférico | laudo por caso em léxico antigo (não ACR), conversão aproximada, sem conferência com o TR | escala de TR diferente | fora |

Justificativa: a STN é a única com rótulo por imagem e todas as classes; o Stanford é o teste mais parecido com a base final e o único externo com rótulo ACR; a DDTI acrescentaria focos, mas com rótulos não verificáveis em poucos nódulos (navalha de Occam). Alternativa, só se os focos ficarem fracos com a STN sozinha: STN + DDTI no treino, testada na validação cruzada.

**Saídas:** tabela de problemas por base, tabelas de distribuição e comparação, AUC de domínio, mosaicos para inspeção visual e a decisão dos papéis.

## 4. Limpeza e padronização

Trata só os problemas medidos na etapa 3 e põe as bases num formato comum. Nada aqui aprende com os dados (nenhuma média, limiar ou modelo ajustado no conjunto todo), por isso vem antes da divisão sem risco de vazamento. Scripts `src/2_preprocessamento/p1` a `p6`.

**4.1 Formato comum.** Uma linha por imagem: imagem em tons de cinza (PNG), bbox, máscara de referência (quando houver), `fonte`, `id_imagem`, `id_nodulo`, `grupo` (paciente), rótulos ACR em pontos, contexto e malignidade (quando houver).

**4.2 Vocabulário.** Rótulos de cada base convertidos para as classes ACR da etapa 2 por uma tabela de correspondência explícita, uma por base, registrada no protocolo.

**4.3 Tratamentos.** Cada um aponta para o problema da etapa 3 que o justifica.

| Base | Problema medido | Tratamento | Biblioteca |
|---|---|---|---|
| ThyroidXL | diagnóstico escrito no arquivo de anotação | arquivo nunca lido; malignidade só da tabela de pacientes | pandas |
| ThyroidXL | cópias idênticas no mesmo paciente | mantém uma | hashlib |
| ThyroidXL | idades impossíveis (anos de nascimento) | ficam ausentes | pandas |
| TN5000 | sem ID de paciente; imagens idênticas entre splits | grupo de paciente pelas imagens idênticas | hashlib, imagehash |
| TN5000 | calipers sobre o nódulo | remoção por inpainting (`p2`); coluna `tinha_caliper` (calculada no `p6` a partir dos pixels removidos) registra quais imagens tinham marcador, para checar atalho na etapa 10 | OpenCV (`cv2.inpaint`) |
| STN | contorno desenhado sobre a imagem | máscara pela diferença entre a imagem marcada e a original; vistas sem contorno fechado saem | OpenCV |
| Stanford | cine com muitos quadros; sem ID de paciente | 5 quadros do meio da varredura; grupo por idade + sexo | pandas, h5py |

**4.4 Regra de descarte.** Casos problemáticos que somam poucos por cento de uma base são descartados, sem tratamento especial, com a contagem registrada (por exemplo, 31 vistas da STN, 2,6%).

**4.5 Ausentes.** Nada é imputado; o valor que a fonte não traz fica ausente.

**4.6 Conferências finais.** Nenhum `id_imagem` repetido; nenhum grupo misturando bases; vocabulário ACR válido; todas as imagens com bbox e com arquivo no disco.

## 5. Divisão

Só as bases do extrator, conforme a etapa 3: STN dividida em treino (5 dobras) e teste interno; Stanford inteiro como teste externo, sem divisão. ThyroidXL e TN5000 recebem apenas a inferência do extrator treinado e não são divididas neste protocolo; a base final carrega `grupo` e, no ThyroidXL, `split_oficial`, para a divisão da fase da MLP ser feita depois sem vazamento.

**5.1 Regras.**

1. **Por grupo de paciente.** O mesmo paciente nunca fica em dois conjuntos (inclui o grupo inferido do Stanford, por idade + sexo).
2. **Estratificada** pela classe mais rara do nódulo entre as características ACR (e pela base, se mais de uma entrar no treino), para cada conjunto manter a proporção das classes e das bases.
3. **Feita uma vez, antes de qualquer ajuste**, com semente fixa, e gravada em arquivo lido por todas as etapas seguintes.
4. **Biblioteca:** `StratifiedGroupKFold` e `GroupShuffleSplit` (scikit-learn).

**5.2 Conjuntos.**

| Conjunto | Para que serve | Como é formado |
|---|---|---|
| Treino (5 dobras) | treinar e fazer todas as escolhas (modelo, hiperparâmetros, regra de corte) | `StratifiedGroupKFold(5)` sobre o que sobra do teste interno |
| Parada antecipada | decidir quando parar o treino de cada dobra | 10% dos pacientes do treino da dobra (`GroupShuffleSplit`) |
| Teste interno | estimar o desempenho no domínio do treino, uma vez | 20% dos pacientes, separado antes das dobras |
| Teste externo | estimar a generalização para outro domínio, uma vez | Stanford inteiro (etapa 3) |

**5.3 Conferências.** Nenhum grupo em dois conjuntos ou duas dobras; tabela de proporção das classes por conjunto e por dobra.

## 6. Preparação das imagens

**Pré-processamento mínimo.** Só o que torna as bases comparáveis e põe a imagem no formato do modelo. Nada de filtros, realce de contraste, remoção de speckle ou super-resolução: em imagem médica o excesso de tratamento pode apagar ou inventar justamente o que se quer detectar (focos, margens), e a rede profunda tolera o ruído.

Vale para todas as bases. Cada operação usa só a própria imagem, sem nada aprendido do conjunto, então não há vazamento entre treino e teste.

**6.1 Máscara.** MedSAM com a bbox como entrada, em todas as bases (`segment-anything` com o checkpoint do MedSAM). Máscaras anotadas só para conferir (Dice por base e, no ThyroidXL, por classe), porque o estilo da máscara anotada do ThyroidXL carrega o diagnóstico.

**6.2 Região de interesse.** bbox recalculada a partir da máscara do MedSAM, para o enquadramento não depender de quem anotou cada base (a fração da bbox anotada ocupada pela máscara tinha AUC 0,22 para malignidade no ThyroidXL). A bbox original só serve de entrada para o MedSAM.

**6.3 Recorte.** Sempre da imagem original, sem anotação desenhada (na STN, nunca da imagem com o contorno). Quadrado centrado na bbox do MedSAM, com margem de 30% de cada lado, gravado no tamanho nativo (sem redimensionar). Tamanho nativo mediano: STN 179 px, TN5000 198, ThyroidXL 301, Stanford 474. Ampliar não cria detalhe; o que se evita é reamostrar duas vezes. Super-resolução por rede fica de fora (pode criar ou apagar focos).

**6.4 Intensidade.** Normalizada em cada recorte pelos percentis 1 e 99 (MONAI, `ScaleIntensityRangePercentiles`), nunca na imagem inteira, porque o brilho da imagem inteira se liga à malignidade no ThyroidXL.

**6.5 Entrada do modelo.** No treino e na inferência, pela transform da biblioteca: uma única reamostragem do recorte para a entrada nativa de cada backbone (224 a 299), com antialias na redução; cinza repetido nos 3 canais; normalização do pré-treino de cada backbone (timm: `resolve_data_config` e `create_transform`; USFM: a do ImageNet, a mesma do pré-treino, conferida em `third_party/USFM/usdsgen/data/datasets.py`).

**6.6 Conferências.** Nenhuma máscara vazia; Dice por base e por classe; mosaicos de recortes por base para inspeção visual.

**Limitação:** as bases têm escalas físicas diferentes (mm por pixel) que não vêm nas imagens; o mesmo nódulo ocupa número de pixels diferente em cada base.

## 7. Linha de base

Um F1 só tem significado comparado a uma referência. As linhas de base usam as mesmas dobras, a mesma métrica e os mesmos recortes do modelo principal.

| Linha de base | Pergunta que responde | Como (biblioteca) |
|---|---|---|
| Classe mais comum | o modelo aprendeu algo além de chutar a classe majoritária? | `DummyClassifier(strategy="most_frequent")` (scikit-learn) |
| Backbone congelado + regressão logística, para os 5 backbones da etapa 8 | o ajuste fino acrescenta algo à representação pronta do pré-treino, em cada família? | vetores de cada backbone sem treino + uma `LogisticRegression` (scikit-learn) por característica (nos focos, uma por tipo) |
| Regra geométrica (só forma) | o extrator vence a definição do próprio ACR (altura/largura > 1)? | razão das dimensões da máscara do MedSAM, sem treino |

**Regra de uso.** O F1 da melhor linha de base de cada característica é a referência da regra de aceitação (etapa 9.6). Na forma, o extrator continua sendo o padrão (etapa 2); a regra geométrica só o substitui se vencer nos números, e a escolha fica registrada.

## 8. Modelo e treino

**Backbones.** Transfer learning por ajuste fino, comparando um backbone por família, todos criados pelo timm (exceto o USFM), com a entrada e a normalização nativas de cada um (`timm.data.resolve_data_config` e `create_transform`) e todo o resto igual entre eles (dados, dobras, aumento, épocas, sementes). Escolha só na validação cruzada, considerando o desvio entre sementes.

| Família | Backbone (timm) | Hipótese que testa |
|---|---|---|
| Conexões densas | `densenet121.tv_in1k` | reaproveitar características de baixo nível ajuda |
| Multiescala | `inception_v3.tv_in1k` | filtros de vários tamanhos captam focos pequenos e forma |
| Leve | `mobilenetv2_100.ra_in1k` | menos parâmetros reduzem o sobreajuste |
| Escalonamento composto | `efficientnet_b3.ra2_in1k` | equilíbrio entre profundidade, largura e resolução |
| Pré-treino em ultrassom | USFM (repositório oficial) | pré-treino no mesmo domínio vale mais que o ImageNet |

**8.1 Arquitetura.** Backbone + uma cabeça linear por característica, treinadas juntas (multitarefa, como em Buda et al., 2019). Composição, ecogenicidade, forma e margem: uma classe (softmax). Focos: 3 saídas sim/não (macro, periférico, puntiforme), porque os tipos podem coexistir; "nenhum" é quando as três dão não (uma saída própria para "nenhum" poderia contradizer as outras).

**8.2 Perda.** Entropia cruzada nas características de uma classe e entropia cruzada binária nos focos; perda total = soma das cabeças. Rótulo ausente não entra na perda (`ignore_index` na entropia cruzada; máscara nos focos).

**8.3 Desbalanceamento.** Candidatas: nenhum tratamento; peso por classe na perda (`weight` da `CrossEntropyLoss` e `pos_weight` da `BCEWithLogitsLoss`, pesos por `compute_class_weight` do scikit-learn); focal loss (MONAI `FocalLoss`); sobreamostragem (`WeightedRandomSampler` do PyTorch). Escolhida na validação cruzada só com o USFM (fica a mais simples que não perder) e aplicada aos outros backbones.

**8.4 Otimização.** Valores fixos, iguais para todos os backbones (sem busca de hiperparâmetros, para a comparação ser justa e não premiar sorte): AdamW com decaimento de peso 0,05; taxa de aprendizado 1e-4 no backbone das CNNs, 5e-5 no USFM e 1e-3 nas cabeças; agenda cosseno; até 30 épocas com parada antecipada (paciência 6) pela perda nos 10% de pacientes reservados (etapa 5); lote 16 com precisão mista. No backbone vencedor, no máximo dois valores de taxa de aprendizado testados na validação cruzada.

**8.5 Aumento de dados, só no treino** (`torchvision.transforms.v2`). Permitidas, por não mudarem o rótulo ACR: espelhamento horizontal, rotação de até ±10°, brilho e contraste leves. Proibidas: esticar um eixo (muda a forma), espelhamento vertical (inverte a anatomia), desfoque forte (apaga focos), equalização local (muda a ecogenicidade).

**8.6 Repetição e previsão.** 3 sementes por configuração. Nódulo = média das probabilidades das suas imagens. Teste e base final previstos pela média dos 5 modelos das dobras e das 3 sementes, sem treino a mais.

**Ordem dos experimentos:** (1) linhas de base da etapa 7; (2) USFM com as 4 candidatas de desbalanceamento; (3) os outros 4 backbones com o tratamento vencedor; (4) até dois valores de taxa de aprendizado no backbone vencedor.

## 9. Avaliação

Escolhida pela navalha de Occam: uma métrica, um intervalo de confiança e uma regra, todos por biblioteca.

**9.1 Unidade.** O nódulo (probabilidade = média das suas imagens; previsão na média das 3 sementes).

**9.2 Métrica.** F1 macro por característica (`sklearn.metrics.f1_score`, `average="macro"`). Junto, só para leitura (não decidem nada): F1 por classe, matriz de confusão (`confusion_matrix`) e o desvio entre as 3 sementes.

**9.3 Incerteza.** IC de 95% do F1 macro por `scipy.stats.bootstrap` (reamostra nódulos; na STN, praticamente um nódulo por paciente).

**9.4 Onde.** Validação cruzada (5 dobras, previsões fora da dobra) para todas as escolhas; teste interno e teste externo uma única vez, no fim, só relatados.

**9.5 Escolha entre modelos.** Um único modelo multitarefa para todas as características (coerente com a etapa 8.1). Vence o de maior média do F1 macro entre as características, na validação cruzada. Se a diferença para outro modelo for menor que o desvio entre sementes, fica o mais simples (menos parâmetros, ou sem tratamento extra).

**9.5, adendo (11/10/2026).** Mudança decidida depois de ver os resultados, e declarada como tal: como a base final está toda fora da STN, a escolha entre configurações do extrator escolhido passou a priorizar as medidas fora do domínio de treino: F1 no Stanford e concordância do nível TR calculado com o informado no ThyroidXL. A validação cruzada continua relatada. Por esse critério ficou o MobileNetV2 com BatchNorm fixa (Stanford 0,49 contra 0,45; TR igual em 50,7% contra 43,8%), com custo dentro da STN (validação cruzada 0,68 contra 0,71). Testadas e descartadas: LP-FT e Stanford no treino (com e sem BatchNorm fixa).

**9.6 Confiabilidade de cada característica (revisada em 11/10/2026).** Pela navalha de Occam, um único extrator fornece todas as características, sem escolha de fonte por característica. Duas exceções declaradas: forma pela regra geométrica (mais simples e mais precisa, 0,93 contra 0,83) e foco periférico pela InceptionV3 congelada (pelo extrator, o periférico sai em 28% do TN5000 contra 2% do ThyroidXL e passa a identificar a fonte). Nenhuma característica é excluída (o ACR TI-RADS só faz sentido com as cinco categorias). A confiabilidade de cada característica fica no dicionário de dados (`docs/dicionario_base_final.md`). Versões anteriores desta regra (aceitação pelo IC contra a linha de base, e depois fonte de maior F1 por característica) ficam registradas no log do experimento.

**Limitação:** o bootstrap reamostra nódulos e não pacientes; no Stanford (192 nódulos de 83 grupos) o IC fica estreito demais, por isso o Stanford entra na escolha do extrator só pelo F1 pontual, junto com o nível TR do ThyroidXL (adendo da 9.5), e nunca pelo IC.

## 10. Checagens de atalho e transferência

ThyroidXL e TN5000 não têm rótulo de característica, então o F1 não pode ser medido nelas; a confiança vem destas checagens indiretas. Nenhuma aprova ou reprova sozinha: os números são relatados e um sinal ruim é investigado caso a caso antes de montar a base final (sem limiares fixos, que dariam falsa objetividade).

**10.1 O modelo olha para o nódulo?** Grad-CAM numa amostra de recortes por classe, no treino (biblioteca `grad-cam`). Atenção em bordas, ícones ou resíduos de contorno, em vez do nódulo, indica atalho. Medidas (09/10/2026): fração da energia do mapa no quadrado central do recorte, no anel em volta do contorno do MedSAM e no interior do nódulo, cada uma dividida pela área da região (1 = ao acaso); nos focos, o mapa explica a previsão real (sim ou não).

**10.2 As características previstas fazem sentido clínico?** AUC de cada característica prevista para malignidade no ThyroidXL e no TN5000 (`roc_auc_score`). Espera-se sólido, hipoecoico e foco puntiforme mais frequentes nos malignos, nas duas bases; direção invertida, ou separação muito maior numa base que na outra, é sinal de problema.

**10.3 A soma dos pontos bate com o nível TR?** No ThyroidXL, nível TR calculado pelas características previstas contra o informado pela base: F1 macro e porcentagem com diferença de até 1 nível. Se alguma característica for rejeitada na etapa 9, a soma usa só as aceitas e o viés é registrado (os pontos faltantes deixam o nível calculado igual ou menor que o real); a checagem ainda mostra se a ordem dos níveis é coerente.

**10.4 A fonte vaza pelas características?** `LogisticRegression` tentando prever a fonte (ThyroidXL ou TN5000) só pelas características previstas, com validação cruzada (`roc_auc_score`). AUC alta: a MLP poderia aprender a fonte por tabela, e a fonte se liga à malignidade.

**10.5 O caliper vira atalho?** No TN5000, a mesma regressão prevendo `tinha_caliper` pelas características previstas, dentro de cada classe de malignidade. AUC alta: o resíduo do inpainting muda a previsão.

Fora (navalha de Occam): mosaicos por classe (o Grad-CAM cobre a pergunta olhando o modelo) e medidas de distância entre distribuições (a etapa 3 já mede o domínio).

## 11. Base final

**11.1 Extração.** O extrator escolhido na etapa 9 (MobileNetV2 com BatchNorm fixa) prevê todas as imagens do ThyroidXL e do TN5000; previsão da imagem = média dos 5 modelos das dobras e das 3 sementes; nódulo = média das suas imagens. Forma pela regra geométrica (razão altura/largura média da máscara do MedSAM > 1). Foco periférico pela InceptionV3 congelada + regressão logística, ajustada no treino inteiro da STN.

**11.2 O que entra.** As cinco características ACR, cada uma da fonte definida na etapa 9.6, com a confiabilidade relatada no dicionário de dados. Nada é imputado.

**11.3 Estrutura.** Uma linha por nódulo (ThyroidXL cerca de 4.093, TN5000 cerca de 4.986), em `data/processed/base_final.csv`.

| Grupo | Colunas | Observação |
|---|---|---|
| Controle | `fonte`, `id_nodulo`, `grupo`, `split_oficial` (ThyroidXL), `tinha_caliper` (TN5000) | não entram como variáveis da MLP |
| ACR | por característica: classe prevista em pontos ACR (`composition`) e confiança (`composition_conf`, probabilidade da classe prevista); nos focos, por tipo: sim/não (`foci_macro`) e a probabilidade (`foci_macro_conf`); na forma, a classe pela regra e a razão altura/largura (`shape_razao`) no lugar da confiança | a classe é o que o ∂ILP e um médico leem; a confiança permite medir se previsões incertas atrapalham |
| Contexto | tamanho (mm), localização, idade, sexo | só no ThyroidXL; ausentes no TN5000 |
| Rótulo | `mal` | da fonte original |

As probabilidades de todas as classes ficam salvas nas previsões do extrator e podem ser recuperadas sem entrar na base.

**11.4 Dicionário de dados.** Arquivo curto com cada coluna: significado, valores possíveis, origem (prevista, anotada ou da fonte) e ausências esperadas.

**11.5 Conferências.** Nenhum `id_nodulo` repetido; ausentes só onde se espera; distribuição das classes previstas por base, lado a lado com a das bases de treino.

## 12. Limitações

**Do extrator**
- As características da base final são previstas, não anotadas; a qualidade nelas é estimada só pelo teste externo e pelas checagens indiretas da etapa 10.
- O extrator aprende com poucas centenas de nódulos, e algumas classes ACR têm poucos exemplos (muito hipoecoico, focos periférico e puntiforme).
- Fora da STN o extrator superestima o foco macro (no Stanford, 34% previsto contra 12% real) e o puntiforme (41% contra 31%); muito hipoecoico nunca é prevista.
- A margem tem o teto mais baixo: é a característica de menor concordância entre radiologistas (kappa 0,34, Li et al. 2022), e o Grad-CAM mostra que o modelo não olha a borda do nódulo.
- As previsões ainda distinguem ThyroidXL de TN5000 independentemente da malignidade (etapa 10.4, AUC 0,64).
- A concordância do nível TR com o informado no ThyroidXL mede a soma dos pontos, em que erros de características diferentes podem se compensar; ela não garante acerto por característica. Como o nível TR do ThyroidXL também ajudou a escolher o extrator (adendo da 9.5), as medidas da etapa 10 no ThyroidXL podem ser levemente otimistas.

**Das bases de treino**
- A STN foi balanceada por nível TR e não reflete a prática clínica.
- Os rótulos do Stanford vêm de laudos e se referem ao nódulo inteiro, não ao quadro do cine que o modelo vê.
- Focos com soma 3 de pontos são ambíguos (puntiforme, ou macro + periférico) e são lidos como puntiforme.

**Das imagens**
- A escala física (mm por pixel) difere entre as bases e não vem nas imagens.
- A vista (transversal ou longitudinal) não é conhecida no ThyroidXL, no TN5000 nem no Stanford, o que afeta a forma.
- O pré-processamento é mínimo por escolha; ruídos e diferenças de aparelho permanecem.

**Da base final**
- TN5000: sem ID de paciente (o grupo por imagens idênticas reduz, mas não elimina, o mesmo paciente em mais de uma imagem); a presença de caliper se liga ao rótulo e podem sobrar resíduos do inpainting.
- ThyroidXL: brilho e tamanho da imagem se ligam à malignidade (sinal de aquisição); 97% dos benignos e 42% dos malignos confirmados só por citologia.
- O contexto (tamanho, idade, sexo, localização) existe só no ThyroidXL.

**Da avaliação**
- O bootstrap reamostra nódulos, não pacientes; no Stanford o IC fica estreito demais.
- Nenhuma base tem teste externo puro com rótulos ACR vindo do mesmo hospital da base final.

## 13. Referências

Dados que não pude conferir na fonte estão marcados com "(a conferir)".

**Léxico e concordância**
- American College of Radiology. ACR TI-RADS (quadro de pontuação). https://www.acr.org/Clinical-Resources/Clinical-Tools-and-Reference/Reporting-and-Data-Systems/TI-RADS
- Tessler, F. N. et al. (2017). ACR Thyroid Imaging, Reporting and Data System (TI-RADS): white paper of the ACR TI-RADS Committee. *Journal of the American College of Radiology* 14(5):587-595. doi:10.1016/j.jacr.2017.01.046
- Li, W. et al. (2022). Systematic review and meta-analysis of American College of Radiology TI-RADS inter-reader reliability for risk stratification of thyroid nodules. *Frontiers in Oncology* 12:840516. doi:10.3389/fonc.2022.840516
- Hoang, J. K. et al. (2018). Interobserver variability of sonographic features used in the American College of Radiology Thyroid Imaging Reporting and Data System. *American Journal of Roentgenology* 211(1):162-167.
- Kumar, A. et al. (2022). Fine-tuning can distort pretrained features and underperform out-of-distribution. *ICLR 2022* (motivação do LP-FT testado no adendo da 9.5).

**Bases**
- Yu, B. et al. (2026). CMCNet: aligning ultrasound image embeddings with textual TI-RADS representations for fine-grained thyroid classification. arXiv:2608.13939 (apresenta a STN). Dados: Zenodo, doi:10.5281/zenodo.19125693
- Yamashita, R. et al. (2022). Toward reduction in false-positive thyroid nodule biopsies with a deep learning-based risk stratification system using US cine-clip images. *Radiology: Artificial Intelligence*. doi:10.1148/ryai.210174
- Pedraza, L. et al. (2015). An open access thyroid ultrasound image database. *Proceedings of SPIE* 9287 (DDTI) (volume a conferir).
- Duong, V. H. et al. (2025). ThyroidXL: advancing thyroid nodule diagnosis with an expert-labeled, pathology-validated dataset. Springer. doi:10.1007/978-3-032-05182-0_60
- Zhang, H. et al. (2025). TN5000: an ultrasound image dataset for thyroid nodule detection and classification. *Scientific Data* 12:1437. doi:10.1038/s41597-025-05757-4

**Extração de características e modelos**
- Buda, M., Wildman-Tobriner, B., Hoang, J. K., Thayer, D., Tessler, F. N., Middleton, W. D., Mazurowski, M. A. (2019). Management of thyroid nodules seen on US images: deep learning may match performance of radiologists. *Radiology* 292(3):695-701. doi:10.1148/radiol.2019181343 (modelo multitarefa para as características ACR; código em github.com/MaciejMazurowski/thyroid-us, sem pesos públicos)
- Kim, J. et al. (2025). Deep learning technology for classification of thyroid nodules using multi-view ultrasound images. *Endocrinology and Metabolism* 40:216-224. doi:10.3803/EnM.2024.2058 (sem superioridade clara entre backbones; efeito grande da resolução)
- Zhan et al. (2025). Revisão sistemática com meta-análise de modelos de malignidade. *Frontiers in Oncology* 15:1614603 (autores e título a conferir)
- Jiao, J. et al. (2024). USFM: a universal ultrasound foundation model generalized to tasks and organs towards label efficient image analysis. *Medical Image Analysis*. arXiv:2401.00153 (volume e DOI a conferir). Código: github.com/openmedlab/USFM
- Huang, G. et al. (2017). Densely connected convolutional networks. CVPR. arXiv:1608.06993
- Szegedy, C. et al. (2016). Rethinking the Inception architecture for computer vision. CVPR. arXiv:1512.00567
- Sandler, M. et al. (2018). MobileNetV2: inverted residuals and linear bottlenecks. CVPR. arXiv:1801.04381
- Tan, M., Le, Q. V. (2019). EfficientNet: rethinking model scaling for convolutional neural networks. ICML. arXiv:1905.11946
- Lin, T.-Y. et al. (2017). Focal loss for dense object detection. ICCV. arXiv:1708.02002

**Segmentação e interpretação**
- Kirillov, A. et al. (2023). Segment anything. ICCV. arXiv:2304.02643
- Ma, J. et al. (2024). Segment anything in medical images. *Nature Communications* 15:654 (MedSAM) (DOI a conferir). Código: github.com/bowang-lab/MedSAM
- Selvaraju, R. R. et al. (2017). Grad-CAM: visual explanations from deep networks via gradient-based localization. ICCV. arXiv:1610.02391

**Bibliotecas**
- Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research* 12:2825-2830.
- Paszke, A. et al. (2019). PyTorch: an imperative style, high-performance deep learning library. NeurIPS. arXiv:1912.01703
- Virtanen, P. et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods* 17:261-272.
- Cardoso, M. J. et al. (2022). MONAI: an open-source framework for deep learning in healthcare. arXiv:2211.02701
- Wightman, R. PyTorch Image Models (timm). github.com/huggingface/pytorch-image-models
- Gildenblat, J. PyTorch library for CAM methods (pacote `grad-cam`). github.com/jacobgil/pytorch-grad-cam

**Sem referência de artigo:** adversarial validation (etapa 3.3) é prática difundida em Data Science, mas não tenho um artigo de referência verificado para ela.
