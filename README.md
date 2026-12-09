# Detecção de Fraudes em Transações de Cartão de Crédito

Projeto do Bootcamp **Bradesco – Agentes de IA do Zero à Prática** (DIO): um modelo que identifica fraudes em transações reais de cartão de crédito, numa base em que a fraude é rara.

📓 Notebook: [`deteccao_de_fraudes.ipynb`](deteccao_de_fraudes.ipynb)
📊 Base de dados: [creditcard.csv](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv). O notebook lê a base direto do link, sem salvar o arquivo no repositório, porque ele passa do limite de 100 MB do GitHub.

## Resultado em uma linha

O **XGBoost com limiar de decisão 0,3** detectou **103 das 123 fraudes do conjunto de teste (recall 0,84)**, gerando só **16 alarmes falsos em mais de 71 mil transações normais (precisão 0,87)**.

## O problema e por que o desbalanceamento muda a avaliação

A base tem 284.807 transações, e só **0,17%** são fraude (`Class = 1`). Um modelo que responde "não é fraude" para tudo acerta 99,8% das vezes e não serve para nada. A regressão logística deste projeto mostra isso na prática: ela teve **97,5% de acurácia**, mas só **5,9% de precisão** na classe fraude. Ou seja, de cada 100 transações que ela bloqueasse, 94 seriam de clientes legítimos.

Por isso a acurácia foi deixada de lado e o foco ficou na classe de fraude:

- **Recall:** de todas as fraudes reais, quantas o modelo encontrou;
- **Precisão:** das transações que o modelo marcou como fraude, quantas eram mesmo fraude;
- **F1:** o equilíbrio entre recall e precisão;
- **PR AUC:** área sob a curva de precisão e recall, mais informativa que a ROC num problema desbalanceado.

## Preparação dos dados

- A base não tem valores ausentes. Tem 1.081 linhas duplicadas, que foram mantidas porque podem ser transações repetidas legítimas.
- `Amount`: apliquei `np.log1p` para reduzir a cauda longa dos valores.
- `Time`: transformei em **hora do dia** (`Hour`), uma variável de comportamento ao longo do tempo.
- Separei treino e teste (75/25) com `stratify=y`. A proporção de fraude ficou em 0,173% nos dois conjuntos.
- Coloquei o `StandardScaler` **dentro de um `Pipeline`**, para que a padronização seja ajustada só nos dados de treino.

## Comparação entre os modelos (limiar 0,5, classe fraude)

| Modelo | Precisão | Recall | F1 | ROC AUC | PR AUC |
|---|---|---|---|---|---|
| Regressão Logística (`class_weight='balanced'`) | 0,0588 | **0,8862** | 0,1102 | 0,9722 | 0,7058 |
| Random Forest (`class_weight='balanced'`) | **0,9579** | 0,7398 | 0,8349 | 0,9645 | 0,8461 |
| XGBoost (`scale_pos_weight`) | 0,8783 | 0,8211 | **0,8487** | **0,9780** | **0,8598** |

- A **regressão logística** encontra muitas fraudes, mas marca transações normais demais: foram cerca de 1.750 alarmes falsos no teste.
- O **Random Forest** quase não erra quando acusa fraude, mas deixa passar 1 em cada 4 fraudes.
- O **XGBoost** tem o melhor equilíbrio (maior F1 e maior PR AUC) e foi o modelo escolhido.

## Limiar de decisão

Com o limiar padrão de 0,5, o modelo só marca como fraude o que tem mais de 50% de probabilidade. Fiz uma varredura de 0,1 a 0,7 para os três modelos:

| Modelo | Limiar | Precisão | Recall | F1 | Fraudes detectadas | Alarmes falsos |
|---|---|---|---|---|---|---|
| Random Forest | 0,5 | 0,9579 | 0,7398 | 0,8349 | 91 de 123 | 4 |
| Random Forest | 0,3 | 0,8850 | 0,8130 | 0,8475 | 100 de 123 | 13 |
| XGBoost | 0,5 | 0,8783 | 0,8211 | 0,8487 | 101 de 123 | 14 |
| **XGBoost** | **0,3** | **0,8655** | **0,8374** | **0,8512** | **103 de 123** | **16** |

**Limiar escolhido: 0,3 no XGBoost.** Em fraude, deixar passar uma fraude custa mais caro que revisar uma transação legítima. Baixar o limiar para 0,3 recuperou mais 2 fraudes, com o custo de só 2 alarmes falsos a mais, e ainda deu o maior F1 de todos.

## GridSearchCV pelo recall

Busquei hiperparâmetros do Random Forest dentro do Pipeline, com validação cruzada estratificada (3 folds) e **recall** como critério. Para caber no tempo do Colab, a busca rodou numa amostra de 40 mil transações normais com todas as fraudes do treino.

- **Melhores parâmetros:** `max_depth=8`, `min_samples_leaf=5`, `n_estimators=100` (recall médio de 0,84 na validação cruzada).
- **No teste:** o recall subiu de 0,74 para 0,83, mas a precisão caiu de 0,96 para 0,68 (F1 de 0,75).

**Aprendizado:** escolher só pelo recall faz a busca preferir árvores rasas, que marcam fraude com mais facilidade e geram mais alarmes falsos. Por isso o modelo final continuou sendo o XGBoost.

## Undersampling x oversampling

Treinei a regressão logística (sem `class_weight`) com cada técnica:

| Técnica | Precisão | Recall | F1 | PR AUC |
|---|---|---|---|---|
| Undersampling (5 normais para cada fraude) | 0,2253 | 0,8537 | 0,3565 | 0,6937 |
| Oversampling (fraudes replicadas até 10% das normais) | 0,4393 | 0,8537 | 0,5801 | 0,7140 |

As duas técnicas chegaram ao mesmo recall, mas o **oversampling teve o dobro de precisão**, porque o modelo continua vendo todas as transações normais. Mesmo assim, as duas ficaram bem abaixo do XGBoost.

## O que o SHAP mostrou

As variáveis que mais pesaram nas decisões do XGBoost foram **V14, V4, V12 e V10**, nessa ordem. Depois delas vêm V8, o valor da transação (`Amount_log`) e V7.

- **V14** é de longe a mais importante: valores **baixos** de V14 empurram fortemente a transação para "fraude".
- **V4** funciona ao contrário: valores **altos** aumentam a chance de fraude.
- **V12** e **V10** seguem o padrão de V14: valores baixos indicam fraude.

Como V1 a V28 vêm de um PCA feito para proteger a privacidade, não dá para saber o que cada uma significa no mundo real. O SHAP mostra a direção do efeito de cada uma, o que deixa o modelo auditável.

## O que mudei em relação ao que a Expert fez

- Criei a variável **`Hour`** a partir de `Time`, em vez de usar o tempo bruto.
- Levei o **Random Forest para o Pipeline** e fiz o GridSearchCV nele. Assim descobri que otimizar só pelo recall piora o F1.
- Fiz uma **varredura de limiares** de 0,1 a 0,7 nos três modelos, em vez de testar só 0,3, e mostrei o resultado em fraudes detectadas e alarmes falsos.
- Comparei **undersampling e oversampling** com as mesmas métricas.
- Usei a **PR AUC** para ranquear os modelos, além das curvas.

## Próximos passos

- Testar SMOTE e comparar com o oversampling simples.
- Rodar o GridSearchCV no XGBoost usando F1 ou PR AUC como critério, em vez de só recall.
- Remover as linhas duplicadas e medir o impacto.

## Como rodar

1. Abra o notebook no [Google Colab](https://colab.research.google.com/).
2. Clique em *Ambiente de execução → Executar tudo*. A primeira célula instala `xgboost` e `shap`.

## Tecnologias

Python · pandas · NumPy · scikit-learn · XGBoost · SHAP · Matplotlib
