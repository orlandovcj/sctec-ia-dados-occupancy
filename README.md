# SmartOccupancy IoT — Pipeline Preditivo para Eficiência Energética Predial

Projeto de Ciência de Dados e Machine Learning voltado à **detecção inteligente de ocupação de ambientes** a partir de sensores IoT ambientais, com foco em eficiência energética predial no contexto da **Indústria 4.0**.

---

## Problema de Negócio e Objetivo

Em edifícios comerciais e corporativos, sistemas de **HVAC (aquecimento, ventilação e ar-condicionado)** e **iluminação** frequentemente permanecem ligados em salas desocupadas, gerando desperdício energético e custos operacionais elevados.

O objetivo deste projeto é construir e validar um pipeline preditivo capaz de classificar, em tempo real, se um ambiente está **Desocupado (`0`)** ou **Ocupado (`1`)** a partir de medições físicas coletadas por sensores ambientais (`Temperature`, `Humidity`, `Light`, `CO2` e `HumidityRatio`), permitindo o acionamento ou desligamento automático de HVAC e iluminação sem depender de câmeras ou memorização temporal.

---

## Arquitetura e Fluxo do Pipeline (Etapas 1 a 7)

O desenvolvimento está concentrado no notebook [`pipeline_ocupacao_iot.ipynb`](pipeline_ocupacao_iot.ipynb) e segue 7 etapas estruturadas:

1. **Etapa 1 — Análise Exploratória (EDA):**
   - Carregamento da base `data/occupancy.csv` (`20.560` registros, `7` colunas, sem valores nulos).
   - Análise de distribuições (histogramas com KDE), proporção da variável alvo `Occupancy` e matriz de correlação de Pearson (destacando `Light` com `0,91` de correlação com a ocupação e alta colinearidade entre `Humidity` e `HumidityRatio`).
2. **Etapa 2 — Limpeza e Preparação dos Dados:**
   - Remoção da coluna `date` para evitar memorização temporal e garantir que o modelo dependa apenas dos sensores físicos.
   - Remoção de `1.441` linhas duplicadas surgidas após a exclusão de `date`, resultando em `19.119` registros únicos (`75,17%` classe `0` e `24,83%` classe `1`).
   - Verificação de nulos com `SimpleImputer(strategy="median")` e inspeção de _outliers_ via boxplots (regra de Tukey), mantendo os extremos físicos de `CO2`, `Light` e `Temperature` por representarem eventos reais de ocupação.
3. **Etapa 3 — Feature Engineering:**
   - Criação de duas variáveis derivadas: `indice_calor_umidade` (`Temperature * Humidity`) e `razao_co2_luz` (`CO2 / (Light + 1)`).
   - Validação de valores inválidos (`NaN`, `+/-inf`) e análise de correlação em `df_novas_features`: descarte de `indice_calor_umidade` por redundância (`1,00` com `HumidityRatio`) e manutenção de `razao_co2_luz` (`-0,58` com `Occupancy`).
4. **Etapa 4 — Divisão dos Dados e Modelo Baseline:**
   - Divisão estratificada em **80% Treino (`15.295` registros)** e **20% Teste (`3.824` registros)** com `random_state=42` e `stratify=y`.
   - Treinamento do modelo baseline `DecisionTreeClassifier(max_depth=3, min_samples_split=10, random_state=42)` sem escalonamento.
5. **Etapa 5 — Escalonamento de Variáveis:**
   - Aplicação de `StandardScaler` ajustado exclusivamente no conjunto de treino (`fit_transform` em `X_train` e `transform` em `X_test`) para uso no algoritmo KNN, evitando _data leakage_.
6. **Etapa 6 — Ajuste de Parâmetros e Combate ao Overfitting:**
   - **KNN (`KNeighborsClassifier`):** avaliação de `K` em `[1, 3, 5, 7, 9, 11]`. `K = 1` apresentou _overfitting_ (`100,00%` treino vs. `99,50%` teste); `K = 3` atingiu o melhor equilíbrio (`99,58%` treino e `99,50%` teste).
   - **Árvore de Decisão (`DecisionTreeClassifier`):** avaliação de `max_depth` em `[1, 3, 5, 7, 9, None]`. Árvores profundas (`max_depth=9` e `None`) apresentaram sobreajuste; `max_depth = 7` obteve a melhor generalização (`99,37%` treino e `99,22%` teste).
7. **Etapa 7 — Avaliação Final e Comparação de Modelos:**
   - Consolidação comparativa no conjunto de teste (`3.824` amostras) por meio de métricas de classificação (Acurácia, Precision, Recall e F1-Score da classe `1`) e análise lado a lado das matrizes de confusão (Falsos Positivos e Falsos Negativos).

---

## Tabela Resumo dos Resultados (Conjunto de Teste)

| Modelo                                                                         |     Escalonamento      | Acurácia Teste | Precision (Classe 1) | Recall (Classe 1) | F1-Score (Classe 1) |   FP   |  FN   | Total de Erros |
| :----------------------------------------------------------------------------- | :--------------------: | :------------: | :------------------: | :---------------: | :-----------------: | :----: | :---: | :------------: |
| **Baseline** (`DecisionTreeClassifier`, `max_depth=3`, `min_samples_split=10`) |          Não           |   **98,82%**   |        0,9575        |    **0,9968**     |       0,9768        |   42   | **3** |       45       |
| **Árvore de Decisão Ajustada** (`DecisionTreeClassifier`, `max_depth=7`)       |          Não           |   **99,22%**   |        0,9732        |      0,9958       |       0,9844        |   26   |   4   |       30       |
| **KNN Ajustado** (`KNeighborsClassifier`, `K=3`)                               | Sim (`StandardScaler`) |   **99,50%**   |      **0,9844**      |      0,9958       |     **0,9900**      | **15** |   4   |     **19**     |

> **Conclusão:** O modelo **KNN (`K = 3`)** apresentou o melhor desempenho geral (`99,50%` de acurácia e apenas `19` erros em `3.824` amostras), reduzindo os falsos positivos em `64,3% (de 42 para 15)` em relação ao baseline mantendo `99,58%` de _recall_ na detecção de ambientes ocupados.

---

## Tecnologias Utilizadas

- **Python 3.13**
- **Pandas** & **NumPy** — manipulação, limpeza e engenharia de atributos
- **Matplotlib** & **Seaborn** — visualização exploratória e matrizes de confusão
- **Scikit-Learn** — pré-processamento (`SimpleImputer`, `StandardScaler`), particionamento estratificado e modelagem (`DecisionTreeClassifier`, `KNeighborsClassifier`)
- **Jupyter Notebook** — ambiente interativo de experimentação
- **Git / GitHub** — versionamento de código

---

## Como Executar o Projeto

1. **Clone o repositório:**

   ```bash
   git clone https://github.com/orlandovcj/sctec-ia-dados-occupancy.git
   cd sctec-ia-dados-occupancy
   ```

2. **Crie e ative o ambiente virtual (`.venv`):**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Instale as dependências:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Execute o notebook:**
   - Abra o arquivo `pipeline_ocupacao_iot.ipynb` no VS Code ou Jupyter Lab/Notebook, selecione o kernel `.venv` e execute as células sequencialmente (**Run All**).

---

## Melhorias Futuras

- **API REST para Inferência em Tempo Real:** disponibilizar um microsserviço com **FastAPI** recebendo leituras JSON dos sensores IoT e retornando a predição de ocupação em baixa latência.
- **Modelos de Ensemble:** testar **Random Forest** e **Gradient Boosting** (XGBoost / LightGBM) para comparar ganho de performance e interpretabilidade.

---

## Vídeo de Apresentação

- **Link do vídeo (YouTube):** [https://youtu.be/bAI8qPcmqfc](https://youtu.be/bAI8qPcmqfc)

---

## Notas sobre uso de IA

- Em estrita observância aos requisitos da atividade, esta projeto utilizou recursos de IA apenas para correção de sintaxe das funções utilizadas em alguns trechos de código.
- IA também foi utilizada como fonte de consulta adicional ao material fornecido pelo professor acerca de termos e definições relacionados à machine learning.
