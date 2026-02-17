import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import yfinance as yf
import matplotlib.pyplot as plt

regime_labels = {
    0: {'label': 'Bull', 'color': 'green'},
    1: {'label': 'Bear', 'color': 'red'},
    2: {'label': 'Sideways', 'color': 'blue'}
}

def build_features(df):
    features = pd.DataFrame(index=df.index)

    features['returns'] = df['Close'].pct_change()

    features['volatility'] = features['returns'].rolling(window=21).std()
 
    features['ma50'] = df['Close'].rolling(window=50).mean()
    features['ma200'] = df['Close'].rolling(window=200).mean()

    delta = df['Close'].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.rolling(window=14).mean()
    roll_down = down.rolling(window=14).mean()
    rs = roll_up / roll_down
    features['rsi'] = 100 - (100 / (1 + rs))
    features = features.dropna()
    return features


def classify_regimes(features, method='kmeans'):

    X = features[['returns', 'volatility', 'rsi']].values
    kmeans = KMeans(n_clusters=3, random_state=42)
    clusters = kmeans.fit_predict(X)

    cluster_stats = pd.DataFrame({
        'returns': features['returns'].groupby(clusters).mean(),
        'volatility': features['volatility'].groupby(clusters).mean()
    })

    bull = cluster_stats['returns'].idxmax()
    bear = cluster_stats['returns'].idxmin()
    sideways = [i for i in cluster_stats.index if i not in [bull, bear]][0]
    mapping = {bull: 0, bear: 1, sideways: 2}
    regimes = np.array([mapping[c] for c in clusters])
    return regimes

df = yf.download('SPY', start='2000-01-01', end=None)
if df is None or df.empty:
    print('Failed to download SPY data. Please check your internet connection or ticker symbol.')

df = df.dropna()

# Feature engineering
features = build_features(df)
if features.empty:
    print('Feature engineering resulted in empty DataFrame. Not enough data for indicators.')


# Regime classification
regimes = classify_regimes(features)
if regimes is None or len(regimes) == 0:
    print('Regime classification failed. No regimes detected.')


# Visualization (align to features index)
fig, ax = plt.subplots(figsize=(14, 7))
ax.plot(df['Close'], label='SPY Price', color='black')

# Only shade for the features index (regimes length)
features_index = df.index[-len(regimes):]
for regime in regime_labels:
    mask = (regimes == regime)
    ax.fill_between(features_index, df['Close'].min(), df['Close'].max(), where=mask, alpha=0.2,
                    color=regime_labels[regime]['color'], label=regime_labels[regime]['label'])

# Add legend
handles = [plt.Line2D([0], [0], color=regime_labels[r]['color'], lw=4, label=regime_labels[r]['label']) for r in regime_labels]
ax.legend(handles=handles, loc='upper left')
ax.set_title('SPY Price with Market Regimes')
ax.set_xlabel('Date')
ax.set_ylabel('Price')
plt.tight_layout()
plt.show()

