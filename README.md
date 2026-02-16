# ⚽ Football Match Predictor (Monte Carlo Simulation)

Projekt analityczny wykorzystujący **symulację Monte Carlo** oraz **rozkład Poissona** do przewidywania wyników końcowych w ligach piłkarskich (TOP 5 Europy).

![Symulacja Monte Carlo - La Liga 2025/2026](chart_La_Liga.png)

## 🎯 Cel projektu
Stworzenie narzędzia, które na podstawie historycznych danych z bieżącego sezonu:
1. Oblicza siłę ataku i obrony każdej drużyny (Home/Away).
2. Symuluje pozostałe mecze sezonu **1 000 000 razy**.
3. Oblicza prawdopodobieństwo zdobycia mistrzostwa dla każdego zespołu.

## 🛠 Technologie
* **Python 3.x**
* **Pandas & NumPy** (Data Manipulation & Math)
* **Seaborn & Matplotlib** (Data Visualization)
* **Requests** (Data Scraping)

## 🚀 Jak uruchomić?
1. Sklonuj repozytorium.
2. Zainstaluj wymagane biblioteki:
   ```bash
   pip install -r requirements.txt