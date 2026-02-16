import pandas as pd
import numpy as np
import requests
import io
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

# --- KONFIGURACJA ---
# Słownik z kodami lig na stronie football-data.co.uk
# E0 = Premier League, SP1 = La Liga, D1 = Bundesliga, I1 = Serie A, F1 = Ligue 1
LEAGUES = {
    '1': {'name': 'Premier League', 'code': 'E0'},
    '2': {'name': 'La Liga', 'code': 'SP1'},
    '3': {'name': 'Bundesliga', 'code': 'D1'},
    '4': {'name': 'Serie A', 'code': 'I1'},
    '5': {'name': 'Ligue 1', 'code': 'F1'}
}

SEASON = '2526'  # Sezon 2025/2026
N_SIMULATIONS = 1000000 

# --- FUNKCJE ---

def get_data(league_code):
    url = f"https://www.football-data.co.uk/mmz4281/{SEASON}/{league_code}.csv"
    
    try:
        s = requests.get(url).content
        df = pd.read_csv(io.StringIO(s.decode('utf-8')))
        
        cols = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']
        if all(c in df.columns for c in cols):
            df = df[cols].dropna()
            df.columns = ['Data', 'Gospodarz', 'Gosc', 'Gole_Dom', 'Gole_Wyjazd']
            return df
        else:
            print("❌ Błąd: Brak wymaganych kolumn w pliku źródłowym.")
            return None
    except Exception as e:
        print(f"❌ Błąd pobierania: {e}")
        return None

def calculate_strength(df):
    avg_home = df['Gole_Dom'].mean()
    avg_away = df['Gole_Wyjazd'].mean()
    
    home_stats = df.groupby('Gospodarz').agg({'Gole_Dom': 'mean', 'Gole_Wyjazd': 'mean'})
    away_stats = df.groupby('Gosc').agg({'Gole_Wyjazd': 'mean', 'Gole_Dom': 'mean'})
    
    stats = pd.merge(home_stats, away_stats, left_index=True, right_index=True)
    stats.columns = ['Home_Scored', 'Home_Conceded', 'Away_Scored', 'Away_Conceded']
    
    metrics = pd.DataFrame(index=stats.index)
    metrics['Attack_Home'] = stats['Home_Scored'] / avg_home
    metrics['Defense_Home'] = stats['Home_Conceded'] / avg_away
    metrics['Attack_Away'] = stats['Away_Scored'] / avg_away
    metrics['Defense_Away'] = stats['Away_Conceded'] / avg_home
    
    return metrics, avg_home, avg_away

def simulate_season(df_played, metrics, avg_home, avg_away):
    teams = metrics.index.tolist()
    
    start_points = {team: 0 for team in teams}
    for _, row in df_played.iterrows():
        if row['Gole_Dom'] > row['Gole_Wyjazd']: start_points[row['Gospodarz']] += 3
        elif row['Gole_Wyjazd'] > row['Gole_Dom']: start_points[row['Gosc']] += 3
        else:
            start_points[row['Gospodarz']] += 1
            start_points[row['Gosc']] += 1
            
    played_pairs = set(zip(df_played['Gospodarz'], df_played['Gosc']))
    matches_to_play = []
    
    for h in teams:
        for a in teams:
            if h != a and (h, a) not in played_pairs:
                h_exp = metrics.loc[h, 'Attack_Home'] * metrics.loc[a, 'Defense_Away'] * avg_home
                a_exp = metrics.loc[a, 'Attack_Away'] * metrics.loc[h, 'Defense_Home'] * avg_away
                matches_to_play.append((h, a, h_exp, a_exp))
                
    print(f"🎲 Symuluję {len(matches_to_play)} meczów x {N_SIMULATIONS} razy...")

    results = defaultdict(list)
    
    for i in range(N_SIMULATIONS):
        current_points = start_points.copy()
        
        for h, a, h_exp, a_exp in matches_to_play:
            h_g = np.random.poisson(h_exp)
            a_g = np.random.poisson(a_exp)
            
            if h_g > a_g: current_points[h] += 3
            elif a_g > h_g: current_points[a] += 3
            else:
                current_points[h] += 1
                current_points[a] += 1
        
        final_table = sorted(current_points.items(), key=lambda x: x[1], reverse=True)
        for rank, (team, _) in enumerate(final_table):
            results[team].append(rank + 1)
            
    return results

def visualize_results(results, league_name):
    summary = []
    for team, ranks in results.items():
        win_prob = (np.array(ranks) == 1).mean() * 100
        summary.append({'Drużyna': team, 'Szansa na Mistrza': win_prob})
        
    df_res = pd.DataFrame(summary).sort_values('Szansa na Mistrza', ascending=False)
    df_plot = df_res[df_res['Szansa na Mistrza'] > 0.5]
    
    if df_plot.empty:
        df_plot = df_res.head(5)

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(data=df_plot, y='Drużyna', x='Szansa na Mistrza', palette='magma', hue='Drużyna', legend=False)
    
    for i in ax.containers:
        ax.bar_label(i, fmt='%.1f%%', padding=3)
        
    plt.title(f'Kto wygra {league_name}? (Symulacja Monte Carlo)', fontsize=14, fontweight='bold')
    plt.xlabel('Prawdopodobieństwo (%)')
    plt.ylabel('')
    plt.tight_layout()
    
    filename = f"chart_{league_name.replace(' ', '_')}.png"
    plt.savefig(filename, dpi=150)
    print(f"✅ Wykres zapisany jako: {filename}")
    plt.show()

# --- MAIN ---
if __name__ == "__main__":
    print("--- ⚽ FOOTBALL PREDICTOR 3000 ⚽ ---")
    print("Wybierz ligę do analizy:")
    for k, v in LEAGUES.items():
        print(f"[{k}] {v['name']}")
        
    choice = input("\nTwój wybór (1-5): ")
    
    if choice in LEAGUES:
        league = LEAGUES[choice]
        print(f"\nWybrałeś: {league['name']}")
        
        # 1. Pobierz dane
        df = get_data(league['code'])
        
        if df is not None:
            # 2. Policz metryki
            metrics, avg_h, avg_a = calculate_strength(df)
            
            # 3. Symuluj
            results = simulate_season(df, metrics, avg_h, avg_a)
            
            # 4. Pokaż wynik
            visualize_results(results, league['name'])
            
    else:
        print("❌ Niepoprawny wybór.")