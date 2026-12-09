# Detecção de Fraudes em Transações de Cartão de Crédito

Projeto do Bootcamp **Bradesco – Agentes de IA do Zero à Prática** (DIO): um modelo que identifica fraudes em transações reais de cartão de crédito, numa base em que a fraude é rara.

📓 Notebook: [`deteccao_de_fraudes.ipynb`](deteccao_de_fraudes.ipynb)
📊 Base de dados: [creditcard.csv](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv). O notebook lê a base direto do link, sem salvar o arquivo no repositório, porque ele passa do limite de 100 MB do GitHub.

## O problema e por que o desbalanceamento muda a avaliação

A base tem 284.807 transações, e só **0,17%** são fraude (`Class = 1`). Um modelo que responde "não é fraude" para tudo acerta 99,8% das vezes e não serve para nada. Por isso a acurácia foi deixada de lado e o foco ficou na classe de fraude:

- **Recall:** de todas as fraudes reais, quantas o modelo encontrou;
- **Precisão:** das transações que o modelo marcou como fraude, quantas eram mesmo fraude;
- **F1:** o equilíbrio entre recall e precisão;
- **PR AUC:** área sob a curva de precisão e recall, mais informativa que a ROC num problema desbalanceado.

## Preparação dos dados

- Conferi se havia valores ausentes e medi a proporção de fraudes com `value_counts(normalize=True)`.
- `Amount`: apliquei `np.log1p` para reduzir a cauda longa dos valores.
- `Time`: transformei em **hora do dia** (`Hour`), uma variável de comportamento ao longo do tempo.
- Separei treino e teste (75/25) com `stratify=y`, para manter a mesma proporção de fraudes nos dois.
- Coloquei o `StandardScaler` **dentro de um `Pipeline`**, para que a padronização seja ajustada só nos dados de treino.

## Comparação entre os modelos (limiar 0,5, classe fraude)

| Modelo | Precisão | Recall | F1 | PR AUC |
|---|---|---|---|---|
| Regressão Logística (`class_weight='balanced'`) | _preencher_ | _preencher_ | _preencher_ | _preencher_ |
| Random Forest (`class_weight='balanced'`) | _preencher_ | _preencher_ | _preencher_ | _preencher_ |
| XGBoost (`scale_pos_weight`) | _preencher_ | _preencher_ | _preencher_ | _preencher_ |

> Os valores saem da tabela da seção **4. Avaliar** do notebook.

## Limiar de decisão e SHAP

- **Limiar escolhido:** _preencher_. Na varredura da seção 5.1, reduzir o limiar de 0,5 para 0,3 _preencher: quanto o recall subiu e quanto a precisão caiu_.
- **GridSearchCV:** busca de hiperparâmetros do Random Forest escolhendo pelo **recall**. Melhores parâmetros: _preencher_.
- **SHAP:** _preencher: as variáveis que mais pesaram, por exemplo V14, V4, V12, e em que direção_.

## O que mudei em relação ao que a Expert fez

- Criei a variável **`Hour`** a partir de `Time`, em vez de usar o tempo bruto.
- Levei o **Random Forest para o Pipeline** e fiz o GridSearchCV nele, escolhendo pelo recall.
- Fiz uma **varredura de limiares** de 0,1 a 0,7 para os três modelos, em vez de testar só 0,3.
- Comparei **undersampling e oversampling** na regressão logística.
- Usei a **PR AUC** como métrica de ranking, além das curvas.

## Como rodar

1. Abra o notebook no [Google Colab](https://colab.research.google.com/).
2. Clique em *Ambiente de execução → Executar tudo*. A primeira célula instala `xgboost` e `shap`.

## Tecnologias

Python · pandas · NumPy · scikit-learn · XGBoost · SHAP · Matplotlib
