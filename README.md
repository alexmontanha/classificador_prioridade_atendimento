# 🏥 Classificador de Prioridade de Atendimento com IA

> Laboratório educacional de Machine Learning aplicado a um cenário humanitário real.  
> Aula 09 – Inteligência Artificial | Prof. Alexandre "Montanha" de Oliveira

---

## 📋 Descrição

Este projeto implementa um **classificador de prioridade de atendimento médico** usando uma Árvore de Decisão (`DecisionTreeClassifier`). A partir de dados simples sobre o estado de cada pessoa — idade, tempo de espera e presença de sintomas graves — o modelo decide quem deve ser atendido primeiro.

O código foi desenvolvido como **laboratório prático** para alunos iniciantes em Inteligência Artificial, com foco em compreender o ciclo completo de um projeto de Machine Learning: da criação do dataset até a avaliação crítica dos resultados.

---

## 🌍 Contexto

Imagine um **campo de refugiados** durante uma crise humanitária. Centenas de pessoas precisam de atendimento médico, mas há poucos profissionais disponíveis. A comunicação é difícil, os sistemas estão sobrecarregados e cada decisão de triagem pode significar a diferença entre a vida e a morte.

Nesse cenário, um sistema de IA pode atuar como **ferramenta de apoio à decisão**, ajudando profissionais de saúde a identificar rapidamente quem precisa de atendimento imediato — não para substituir o julgamento humano, mas para organizar e agilizar a triagem com base em dados objetivos.

> ⚠️ **Importante:** Este projeto é educacional e simulado. Em situações reais, qualquer sistema de IA deve ser usado apenas como suporte, sempre sob supervisão de profissionais qualificados.

---

## 🎯 Problema

Com um volume alto de pessoas e recursos limitados, é necessário **classificar cada indivíduo** em um nível de prioridade:

| Prioridade | Significado |
|:----------:|-------------|
| 🔴 **Alta** | Atendimento imediato |
| 🟡 **Média** | Atendimento em breve |
| 🟢 **Baixa** | Pode aguardar |

O desafio computacional é: **dado um conjunto de dados sobre uma pessoa, o modelo deve prever automaticamente a prioridade correta.**

---

## 💡 Solução

O projeto utiliza **aprendizado de máquina supervisionado** — especificamente uma **Árvore de Decisão** — para aprender os padrões presentes nos dados históricos e aplicá-los a novos casos.

O pipeline completo segue estas etapas:

```
Criação dos dados → Exploração → Separação X/y → Treinamento → Teste → Avaliação
```

A Árvore de Decisão foi escolhida por ser:
- **Interpretável**: é possível visualizar e entender as regras aprendidas
- **Didática**: ideal para compreender como o modelo "pensa"
- **Eficiente**: funciona bem mesmo com datasets pequenos

---

## 🗂️ Estrutura dos Dados

O dataset é criado manualmente com 15 registros simulados:

| Variável | Tipo | Descrição |
|----------|------|-----------|
| `idade` | Numérico (inteiro) | Idade da pessoa em anos |
| `tempo_espera` | Numérico (inteiro) | Minutos aguardando atendimento |
| `sintoma_grave` | Binário (0 ou 1) | `1` = possui sintoma grave / `0` = não possui |
| `prioridade` | Categórico | Rótulo alvo: `Alta`, `Media` ou `Baixa` |

**Exemplo de registro:**

| idade | tempo_espera | sintoma_grave | prioridade |
|:-----:|:------------:|:-------------:|:----------:|
| 72 | 10 | 1 | Alta |
| 34 | 60 | 0 | Media |
| 22 | 90 | 0 | Baixa |

---

## 🛠️ Tecnologias Utilizadas

| Tecnologia | Versão recomendada | Finalidade |
|------------|--------------------|------------|
| **Python** | 3.9+ | Linguagem base do projeto |
| **pandas** | 2.x | Criação e manipulação do dataset |
| **scikit-learn** | 1.x | Treinamento e avaliação do modelo de ML |
| **matplotlib** | 3.x | Visualização de gráficos e da árvore de decisão |

---

## ▶️ Como Executar

### 1. Clone o repositório

```bash
git clone https://github.com/alexmontanha/classificador_prioridade_atendimento.git
cd classificador_prioridade_atendimento
```

### 2. (Opcional) Crie um ambiente virtual

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
```

### 3. Instale as dependências

```bash
pip install pandas scikit-learn matplotlib
```

### 4. Execute o script

```bash
python classificador_prioridade.py
```

### 5. Acompanhe a saída

O script imprime cada etapa no terminal e gera dois arquivos de imagem na pasta do projeto:

| Arquivo | Conteúdo |
|---------|----------|
| `grafico_exploracao.png` | Distribuição das prioridades e dispersão idade × tempo de espera |
| `arvore_decisao.png` | Visualização gráfica das regras aprendidas pelo modelo |

> Quando uma janela de gráfico abrir, feche-a para que o script continue para a próxima etapa.

---

## 🔍 Exemplo de Uso

**Entrada** — novos casos para classificação:

| idade | tempo_espera | sintoma_grave |
|:-----:|:------------:|:-------------:|
| 75 | 5 | 1 |
| 10 | 120 | 0 |
| 30 | 40 | 1 |

**Saída** — previsão do modelo:

| idade | tempo_espera | sintoma_grave | prioridade_prevista |
|:-----:|:------------:|:-------------:|:-------------------:|
| 75 | 5 | 1 | Alta |
| 10 | 120 | 0 | Baixa |
| 30 | 40 | 1 | Alta |

**Trecho do código responsável pela previsão:**

```python
novos_casos = pd.DataFrame({
    "idade":         [75, 10,  30],
    "tempo_espera":  [5,  120, 40],
    "sintoma_grave": [1,  0,   1],
})

predicoes = modelo.predict(novos_casos)
```

---

## 🧪 Atividade Prática (Etapa 8)

No final do script há um bloco marcado para experimentação livre:

```python
# ── Modifique estes casos livremente ──────────────────────────
meus_casos = pd.DataFrame({
    "idade":         [4,   50,  90],
    "tempo_espera":  [120, 15,  5],
    "sintoma_grave": [0,   0,   1],
})
```

**Desafios sugeridos:**
1. O que acontece se o tempo de espera for 200 minutos?
2. Uma criança de 4 anos sem sintoma grave, mas esperando 2 horas — qual prioridade?
3. Adicione 5 novos registros ao dataset e retreine o modelo. Os resultados mudam?

---

## ⚠️ Limitações

Este projeto é **inteiramente educacional**. Antes de interpretar os resultados, é essencial compreender suas limitações:

- **Dataset pequeno e simulado:** apenas 15 exemplos criados manualmente. Qualquer modelo treinado com tão poucos dados terá baixa capacidade de generalização.
- **Rótulos definidos por humanos:** os critérios de prioridade foram atribuídos de forma arbitrária para fins didáticos, sem embasamento clínico real.
- **Modelo simplificado:** a Árvore de Decisão com `max_depth=4` captura apenas padrões superficiais dos dados.
- **Não deve ser usado para decisões reais:** este projeto **não** constitui um sistema médico, clínico ou humanitário. Jamais substitua o julgamento de profissionais de saúde por este modelo.
- **Viés latente:** se os dados históricos refletirem desigualdades (ex.: determinados grupos sempre depriorizados), o modelo irá reproduzir e amplificar esse viés.

---

## 📖 O que você aprende com este projeto

Ao percorrer as 9 etapas do laboratório, o aluno desenvolve compreensão prática sobre:

| Conceito | Onde aparece |
|----------|-------------|
| Estrutura de dados tabular | Etapa 2 – criação do DataFrame com pandas |
| Análise exploratória | Etapa 3 – estatísticas e visualizações |
| Separação X / y | Etapa 4 – variáveis de entrada e alvo |
| Treinamento de modelo | Etapa 5 – `fit()` com `DecisionTreeClassifier` |
| Inferência / predição | Etapas 6 e 8 – `predict()` com novos casos |
| Avaliação de modelos | Etapa 7 – `classification_report` e matriz de confusão |
| Ética em IA | Etapa 9 – discussão crítica sobre limitações e responsabilidade |

---

## 🚀 Possíveis Melhorias

Para quem quiser ir além do laboratório introdutório:

- [ ] **Dataset real:** buscar dados públicos de triagem hospitalar (ex.: MIMIC, UCI Repository)
- [ ] **Mais variáveis:** incluir temperatura corporal, pressão arterial, frequência cardíaca
- [ ] **Outros modelos:** comparar com `RandomForestClassifier`, `KNeighborsClassifier`, `SVM`
- [ ] **Validação cruzada:** substituir o `train_test_split` por `cross_val_score` para resultados mais robustos
- [ ] **Balanceamento de classes:** tratar o desbalanceamento entre "Alta", "Média" e "Baixa"
- [ ] **Interface gráfica:** criar um formulário simples com `tkinter` ou `streamlit` para entrada interativa de dados
- [ ] **Redes Neurais:** evoluir para um `MLPClassifier` ou PyTorch, conectando com os próximos tópicos da disciplina

---

## 🗓️ Contexto da Disciplina

Este laboratório faz parte da grade da disciplina de **Inteligência Artificial**:

| Aula | Tema |
|------|------|
| 08 | Conceitos de classificação e aprendizado supervisionado |
| **09** | **Laboratório prático – Classificador de Prioridade (este projeto)** |
| 10 | Modelos de agrupamento (clustering) |
| 11 | Reconhecimento de padrões |
| 12 | Deep Learning e redes neurais |

A Árvore de Decisão treinada neste laboratório é a base conceitual para compreender redes neurais mais profundas nas próximas semanas.

---

## 📚 Referências

- RUSSELL, S.; NORVIG, P. *Inteligência Artificial: uma abordagem moderna*. 4ª ed. Pearson.
- [Documentação scikit-learn – DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)
- [pandas – User Guide](https://pandas.pydata.org/docs/user_guide/index.html)
- [matplotlib – Tutorials](https://matplotlib.org/stable/tutorials/index.html)

---

## 📄 Licença

Este projeto está licenciado sob a [MIT License](LICENSE).  
Uso livre para fins educacionais, com atribuição ao autor.

---

<div align="center">

Desenvolvido com propósito educacional por  
**Prof. Alexandre "Montanha" de Oliveira**  
Disciplina de Inteligência Artificial

</div>
