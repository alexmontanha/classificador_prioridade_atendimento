"""
Aula 09 – Laboratório Prático de Classificação com IA
Classificador de Prioridade de Atendimento

Cenário: Triagem humanitária em campo de refugiados.
O modelo classifica cada pessoa em prioridade Baixa, Média ou Alta.

Requisitos:
    pip install pandas scikit-learn matplotlib
"""

import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("TkAgg")  # Troca para "Agg" se não tiver interface gráfica


# ─────────────────────────────────────────────
# ETAPA 1 – Introdução ao problema
# ─────────────────────────────────────────────
print("=" * 60)
print("ETAPA 1 – Introdução ao problema")
print("=" * 60)
print("""
Cenário:
  Uma organização humanitária atua em um campo de refugiados.
  Diante do alto volume de pessoas e escassez de profissionais,
  é necessário PRIORIZAR quem será atendido primeiro.

  O modelo classifica cada pessoa em:
    Baixa  – pode aguardar
    Media  – atendimento em breve
    Alta   – atendimento imediato

  Variáveis de entrada:
    idade            – idade da pessoa (anos)
    tempo_espera     – minutos aguardando atendimento
    sintoma_grave    – 1 = sim, 0 = não
""")


# ─────────────────────────────────────────────
# ETAPA 2 – Criação manual do dataset
# ─────────────────────────────────────────────
print("=" * 60)
print("ETAPA 2 – Criação do dataset")
print("=" * 60)

dados = {
    "idade":         [72, 5,  34, 89, 22, 60, 45, 3,  55, 28, 67, 14, 40, 80, 19],
    "tempo_espera":  [10, 5,  60, 15, 90, 30, 45, 10, 20, 75, 25, 8,  50, 12, 100],
    "sintoma_grave": [1,  1,  0,  1,  0,  1,  0,  1,  0,  0,  1,  1,  0,  1,  0],
    "prioridade":    [
        "Alta",  "Alta",  "Media", "Alta",  "Baixa",
        "Alta",  "Media", "Alta",  "Media", "Baixa",
        "Alta",  "Alta",  "Media", "Alta",  "Baixa",
    ],
}

df = pd.DataFrame(dados)
print(df.to_string(index=False))
print(f"\nTotal de registros: {len(df)}")
print(f"Distribuição de prioridades:\n{df['prioridade'].value_counts().to_string()}\n")


# ─────────────────────────────────────────────
# ETAPA 3 – Exploração e visualização
# ─────────────────────────────────────────────
print("=" * 60)
print("ETAPA 3 – Exploração dos dados")
print("=" * 60)

print("\nEstatísticas descritivas:")
print(df.describe().to_string())

# Gráfico de barras – distribuição das prioridades
cores = {"Baixa": "green", "Media": "gold", "Alta": "red"}
contagens = df["prioridade"].value_counts()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Exploração do Dataset – Prioridade de Atendimento", fontsize=13)

contagens.plot(
    kind="bar",
    ax=axes[0],
    color=[cores[p] for p in contagens.index],
    edgecolor="black",
)
axes[0].set_title("Distribuição de Prioridades")
axes[0].set_xlabel("Prioridade")
axes[0].set_ylabel("Quantidade")
axes[0].tick_params(axis="x", rotation=0)

# Dispersão: idade x tempo de espera, colorida por prioridade
for prioridade, grupo in df.groupby("prioridade"):
    axes[1].scatter(
        grupo["idade"],
        grupo["tempo_espera"],
        label=prioridade,
        color=cores[prioridade],
        edgecolors="black",
        s=80,
    )
axes[1].set_title("Idade × Tempo de Espera")
axes[1].set_xlabel("Idade (anos)")
axes[1].set_ylabel("Tempo de Espera (min)")
axes[1].legend(title="Prioridade")

plt.tight_layout()
plt.savefig("grafico_exploracao.png", dpi=100)
print("\nGráfico salvo em: grafico_exploracao.png")
plt.show()


# ─────────────────────────────────────────────
# ETAPA 4 – Separação das variáveis X e y
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("ETAPA 4 – Separação de X (entradas) e y (alvo)")
print("=" * 60)

X = df[["idade", "tempo_espera", "sintoma_grave"]]
y = df["prioridade"]

print("\nX (variáveis de entrada):")
print(X.to_string(index=False))
print("\ny (variável alvo / rótulos):")
print(y.values)


# ─────────────────────────────────────────────
# ETAPA 5 – Treinamento do modelo
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("ETAPA 5 – Treinamento com DecisionTreeClassifier")
print("=" * 60)

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.2, random_state=42
)

modelo = DecisionTreeClassifier(max_depth=4, random_state=42)
modelo.fit(X_treino, y_treino)

print("\nModelo treinado com sucesso!")
print(f"  Amostras de treino : {len(X_treino)}")
print(f"  Amostras de teste  : {len(X_teste)}")

# Visualização da árvore
fig2, ax = plt.subplots(figsize=(14, 6))
plot_tree(
    modelo,
    feature_names=["idade", "tempo_espera", "sintoma_grave"],
    class_names=modelo.classes_,
    filled=True,
    rounded=True,
    ax=ax,
)
ax.set_title("Árvore de Decisão – Prioridade de Atendimento")
plt.tight_layout()
plt.savefig("arvore_decisao.png", dpi=100)
print("Árvore de decisão salva em: arvore_decisao.png")
plt.show()

print("\nRegras da árvore (formato texto):")
print(export_text(modelo, feature_names=["idade", "tempo_espera", "sintoma_grave"]))


# ─────────────────────────────────────────────
# ETAPA 6 – Teste com novos exemplos
# ─────────────────────────────────────────────
print("=" * 60)
print("ETAPA 6 – Teste com novos exemplos")
print("=" * 60)

novos_casos = pd.DataFrame({
    "idade":         [75, 10,  30],
    "tempo_espera":  [5,  120, 40],
    "sintoma_grave": [1,  0,   1],
})

predicoes = modelo.predict(novos_casos)

print("\nNovos casos para classificação:")
novos_casos["prioridade_prevista"] = predicoes
print(novos_casos.to_string(index=False))


# ─────────────────────────────────────────────
# ETAPA 7 – Avaliação e interpretação
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("ETAPA 7 – Avaliação do modelo")
print("=" * 60)

y_pred = modelo.predict(X_teste)

print("\nRelatorio de Classificação (conjunto de teste):")
print(classification_report(y_teste, y_pred, zero_division=0))

print("Matriz de Confusão:")
classes = sorted(df["prioridade"].unique())
cm = confusion_matrix(y_teste, y_pred, labels=classes)
cm_df = pd.DataFrame(cm, index=classes, columns=classes)
print(cm_df.to_string())
print("\n  Linhas = real  |  Colunas = previsto")


# ─────────────────────────────────────────────
# ETAPA 8 – Atividade prática
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("ETAPA 8 – Atividade prática")
print("=" * 60)
print("""
Desafio: modifique os dados abaixo e observe como o modelo reage.

  Perguntas para explorar:
    1. O que acontece se você aumentar o tempo de espera para 200?
    2. Uma criança de 4 anos sem sintoma grave, mas esperando 2h:
       qual prioridade seria atribuída?
    3. Adicione 5 novos registros ao dataset e retreine o modelo.
       Os resultados mudam?

Edite a lista 'meus_casos' no código e execute novamente.
""")

# ── Modifique estes casos livremente ──────────────────────────
meus_casos = pd.DataFrame({
    "idade":         [4,   50,  90],
    "tempo_espera":  [120, 15,  5],
    "sintoma_grave": [0,   0,   1],
})
# ──────────────────────────────────────────────────────────────

meus_casos["prioridade_prevista"] = modelo.predict(meus_casos)
print("Resultados dos meus casos:")
print(meus_casos.to_string(index=False))


# ─────────────────────────────────────────────
# ETAPA 9 – Discussão crítica e ética
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("ETAPA 9 – Discussão crítica e ética")
print("=" * 60)
print("""
Perguntas para reflexão:

  1. QUEM decide os critérios de prioridade?
     Os rótulos ("Alta", "Média", "Baixa") foram definidos por humanos.
     O modelo apenas aprende esses padrões — ele não inventa valores.

  2. O modelo pode ERRAR? Qual o custo do erro?
     Sim. Um falso negativo (classificar "Baixa" quando deveria ser "Alta")
     pode custar uma vida. Erros têm consequências reais.

  3. Dataset pequeno = modelo frágil.
     Com apenas 15 exemplos, o modelo não viu muitas situações.
     Dados insuficientes levam a generalizações perigosas.

  4. Quando a IA deve ser apenas uma SUGESTÃO?
     Em decisões que afetam vidas humanas, a IA deve apoiar —
     nunca substituir — o julgamento clínico de um profissional.

  5. Viés nos dados.
     Se os dados históricos refletem desigualdades (ex.: idosos sempre
     depriorizados), o modelo vai reproduzir e amplificar esse viés.

─────────────────────────────────────────────
  Conclusão: IA é uma ferramenta poderosa, mas não neutra.
  Responsabilidade, transparência e supervisão humana são essenciais.
─────────────────────────────────────────────
""")

print("Execução concluída. Arquivos gerados:")
print("  • grafico_exploracao.png")
print("  • arvore_decisao.png")
