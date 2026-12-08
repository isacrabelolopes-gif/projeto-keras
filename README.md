# Redes neurais com Keras: regressão e classificação multiclasse

Projeto acadêmico com duas tarefas supervisionadas: estimar um valor de progressão da doença no conjunto Diabetes e identificar uma de três classes de vinho no conjunto Wine. Ambas as bases vêm com o scikit-learn, sem download separado.

**Integrantes:** Isac Rabelo Teotonio Lopes (RA 617865) e Vinicius de Oliveira Corrêa (RA 638910).

**Artigo técnico:** [ARTIGO_KERAS.pdf](ARTIGO_KERAS.pdf). **Execução e gráficos:** [notebook do Google Colab](https://colab.research.google.com/drive/1Z7eLdAA734z-sT4zlVlPY9KkGJYGzOxe).

## Tecnologias

Python 3, TensorFlow/Keras, scikit-learn, NumPy e Matplotlib.

## Metodologia

Os dados são divididos em 60% para treino, 20% para validação e 20% para teste, com arredondamentos. Na classificação, a divisão é estratificada. O StandardScaler é ajustado somente no treino; na regressão, o alvo também é escalado somente com dados de treino e as previsões são convertidas de volta antes da avaliação. A validação controla o EarlyStopping. O teste é reservado para a avaliação final.

Na regressão, uma rede densa com camadas 64 e 32 usa ReLU e saída linear; é comparada à regressão linear por MAE, RMSE e R². Na classificação, uma rede densa com camadas 32 e 16 usa ReLU e saída softmax; é comparada à regressão logística pela acurácia e F1 macro. O projeto apresenta também a matriz de confusão e as curvas de perda. As comparações usam exatamente o mesmo treino e teste para cada tarefa.

Os modelos e hiperparâmetros foram definidos previamente; uma única divisão não estima a variabilidade dos resultados. A base Diabetes é ilustrativa e não deve ser usada para decisões médicas. Resultados podem variar conforme versões e ambiente.

## Como executar no Google Colab

1. Acesse https://colab.research.google.com/ e crie um notebook.
2. Envie o arquivo `experimentos.py` para a área de arquivos do Colab.
3. Em uma célula, execute `!pip install -q tensorflow scikit-learn matplotlib`.
4. Em outra célula, execute `!python experimentos.py`.
5. Consulte e baixe a pasta `resultados`, gerada após a execução, com `metricas.json` e quatro imagens.

## Como executar no computador

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python experimentos.py
```

## Resultados

Os resultados abaixo foram obtidos no notebook do Colab com TensorFlow 2.21.0 e semente 42. O script gera as métricas em `resultados/metricas.json` e salva quatro gráficos na mesma pasta.

### Regressão — Diabetes

| Modelo | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Rede neural Keras | 40,52 | 51,34 | 0,503 |
| Regressão linear | 42,92 | 54,16 | 0,446 |

Em 89 registros de teste, a rede obteve MAE e RMSE menores e R² maior que a regressão linear.

### Classificação multiclasse — Wine

| Modelo | Acurácia | F1 macro | Acertos |
| --- | ---: | ---: | ---: |
| Rede neural Keras | 94,44% | 94,07% | 34/36 |
| Regressão logística | 97,22% | 97,10% | 35/36 |

A regressão logística acertou uma amostra a mais. Os dois erros da rede foram amostras da classe 2 classificadas como classe 1. As comparações correspondem a uma única divisão dos dados.

## Referências

- KERAS. Documentação da API. https://keras.io/api/
- SCIKIT-LEARN. Diabetes dataset. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html
- SCIKIT-LEARN. Wine dataset. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html
- SCIKIT-LEARN. Pré-processamento. https://scikit-learn.org/stable/modules/preprocessing.html
