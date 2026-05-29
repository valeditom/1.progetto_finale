import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# PARTE 1 - CREATO DATASET DI BASE vendite.csv

# PARTE 2 - PANDAS

df = pd.read_csv("vendite.csv", sep=";")

print(df.head())
print()

print(df.shape)
print()

print(df.info())
print()


# PARTE 3 - ELABORAZIONI CON PANDAS

df["Incasso"] = df["Quantità"]*df["Prezzo"]

print(df["Incasso"].head(10))
print()

incasso_totale = df["Incasso"].sum()

print(f"Incasso totale: { incasso_totale }")
print()

incasso_medio = df.groupby("Negozio")["Incasso"].mean()

print("Incasso medio per negozio: ")
print(incasso_medio)
print()

top_prodotti = df["Prodotto"].value_counts().head(3)

print("Top 3 prodotti venduti:")
print(top_prodotti)
print()

incasso_medio_prodotto = df.groupby(["Negozio", "Prodotto"])["Incasso"].mean()

print("Incasso medio per prodotto:")
print(incasso_medio_prodotto)
print()


# PARTE 4 - USO DI NUMPY

qta_array = df["Quantità"].to_numpy()

print("Array delle quantità: ", qta_array)
print()

quantità_media = np.mean(qta_array)
print(f"Quantità media: { quantità_media }")

quantità_min = np.min(qta_array)
print(f"Quantità minima: { quantità_min }")

quantità_max = np.max(qta_array)
print(f"Quantità massima: { quantità_max }")

deviazione_quantità = np.std(qta_array)
print(f"Deviazione standard: { deviazione_quantità }")

sopra_media = qta_array > quantità_media
percentuale = (np.sum(sopra_media) / len(qta_array)) * 100
print(f"Percentuale prenotazioni sopra la media: {percentuale:.2f}%")
print()

array_confronto = df[["Quantità", "Prezzo"]].to_numpy()

qta_confronto = array_confronto[:,0]
prezzi_confronto = array_confronto[:,1]

incasso_confronto = qta_confronto  * prezzi_confronto
print(incasso_confronto)

# VERIFICA SE COINCIDONO
print(np.allclose(incasso_confronto, df["Incasso"]))


# PARTE 5 - VISUALIZZAZIONE CON MATPLOTLIB

df.groupby("Negozio")["Incasso"].sum().plot(kind="bar")
plt.title("Incasso totale per negozio")
plt.xlabel("Negozio")
plt.ylabel("Incasso")
plt.show()

df.groupby("Prodotto")["Incasso"].sum().plot(kind="pie", autopct="%1.1f%%")
plt.title("Percentuale incassi per prodotto")
plt.show()

df.groupby("Data")["Incasso"].sum().plot(kind="line", marker="o")
plt.title("Andamento giornaliero incassi")
plt.xlabel("Data")
plt.ylabel("Incasso")
plt.xticks(rotation=45)
plt.show()


# PARTE 6 - ANALISI AVANZATA

categorie_prodotti = {
    "Smartphone": "Informatica",
    "Laptop": "Informatica",
    "TV": "Elettrodomestici",
    "Cuffie": "Accessori",
    "Orologio": "Accessori"
}

df["Categoria"] = df["Prodotto"].map(categorie_prodotti)

print("\nIncasso totale per categoria:")
print(df.groupby("Categoria")["Incasso"].sum())

print("\nQuantità media venduta per categoria:")
print(df.groupby("Categoria")["Quantità"].mean())

df.to_csv("vendite_analizzate.csv", index=False)


# PARTE 7 - ESTENSIONI

incasso_medio_categoria = df.groupby("Categoria")["Incasso"].mean()
quantita_media_categoria = df.groupby("Categoria")["Quantità"].mean()

fig, ax = plt.subplots(1,2)
ax[0].bar(incasso_medio_categoria.index, incasso_medio_categoria.values)
ax[1].plot(quantita_media_categoria.index, quantita_media_categoria.values, marker="o")

plt.show()


def top_n_prodotti(n):
    return df.groupby("Prodotto")["Incasso"].sum().sort_values(ascending=False).head(n)

print("\nTop prodotti per incasso:")
print(top_n_prodotti(3))