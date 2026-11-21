# Classificação de feijões com Machine Learning 🫘

Projeto desenvolvido para o trabalho final da disciplina de **Mineração de Dados**, do curso de Ciência da Computação da UFU.

A ideia é comparar quatro algoritmos de classificação para identificar a variedade de um grão de feijão a partir de características como área, perímetro e formato. Além de comparar os modelos, quisemos entender se algumas decisões de pré-processamento realmente fazem diferença nos resultados.

## Dataset

Usamos o [Dry Bean Dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset), disponível no UCI Machine Learning Repository. Ele tem **13.611 registros**, **16 atributos numéricos** e **7 variedades de feijão**.

Na exploração dos dados, encontramos 68 registros duplicados, diferenças grandes de escala entre os atributos, desbalanceamento entre as classes e algumas correlações bem altas. Depois de remover as duplicatas, ficamos com **13.543 registros**.

## O que testamos

Comparamos quatro classificadores:

- **KNN:** 3 e 15 vizinhos;
- **SVM (RBF):** `C = 0.1` e `C = 10`;
- **Regressão Logística:** `C = 0.1` e `C = 10`;
- **Árvore de Decisão:** `max_depth = 10` e `None`.

Também comparamos quatro cenários de pré-processamento:

| Cenário | Atributos | SMOTE |
|---|---|---|
| Baseline | 16 | Não |
| Balanceamento | 16 | Sim |
| Redução de atributos | 14 | Não |
| Redução + balanceamento | 14 | Sim |

Na versão com 14 atributos, retiramos `ConvexArea` e `EquivDiameter` para investigar o efeito da redundância observada na análise exploratória. Não quer dizer que esses atributos sejam inúteis: a ideia é justamente testar isso.

Avaliamos as configurações com **validação cruzada estratificada de 5 folds**, usando F1-macro como métrica principal para selecionar os modelos. Separamos 20% dos dados para teste, sem usá-los nessa seleção. A padronização e o SMOTE ficam dentro dos pipelines, para evitar vazamento de dados entre treino e validação.

## Como executar

Na raiz do projeto, crie e ative um ambiente virtual:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Instale as dependências:

```bash
python -m pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn ucimlrepo jupyter
```

O dataset é carregado diretamente da UCI, então é necessário ter acesso à internet ao executar o programa.

Para rodar apenas o baseline:

```bash
python run.py --balanceamento nenhum --atributos todos
```

Para comparar os quatro cenários usando validação cruzada:

```bash
python run.py --balanceamento ambos --atributos ambos
```

Para fazer a avaliação final no teste e comparar também as duas parametrizações de cada algoritmo no baseline:

```bash
python run.py --balanceamento ambos --atributos ambos --avaliar-teste --comparar-parametros-teste
```

Os resultados são salvos na pasta `resultados/`, incluindo os arquivos CSV e as matrizes de confusão.

## Organização do código

- `run.py` — organiza a execução dos experimentos;
- `src/dry_bean/data.py` — carregamento, remoção de duplicatas e divisão dos dados;
- `src/dry_bean/preprocessing.py` — pipelines com padronização e SMOTE;
- `src/dry_bean/models.py` — classificadores e parâmetros testados;
- `src/dry_bean/experiments.py` — validação cruzada e busca de hiperparâmetros;
- `src/dry_bean/visualisation.py` — matrizes de confusão;
- `notebooks/` — análises exploratórias e estudos auxiliares.

## O que encontramos até agora

O **SVM** apresentou o maior F1-macro entre os modelos avaliados no conjunto de teste. Na validação cruzada, usar SMOTE não melhorou o F1-macro médio, e remover os dois atributos correlacionados praticamente não alterou o desempenho.

Uma coisa interessante foi a confusão entre **DERMASON e SIRA**: essas duas variedades já apareciam como próximas na análise exploratória e também concentraram boa parte dos erros dos classificadores. Já **BOMBAY**, apesar de ser a classe menos frequente, foi classificada corretamente quase sempre.

Os experimentos e a discussão completa dos resultados estão sendo organizados no relatório da disciplina.