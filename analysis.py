import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# DATA LOADING AND CLEANING
# ==========================================
def load_and_clean_data(filepath):
    df = pd.read_csv(filepath)
    if 'Unnamed: 0' in df.columns:
        df.rename(columns={'Unnamed: 0': 'Date'}, inplace=True)
    
    # Clean column names
    df.columns = [col.replace('•', '').strip() for col in df.columns]
    
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    
    # Convert "5%" strings to 0.05 floats
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].str.replace('%', '').astype(float) / 100.0
    return df

market_df = load_and_clean_data('market_data.csv')
invest_df = load_and_clean_data('investment_data.csv')
data = pd.concat([market_df, invest_df], axis=1, join='inner')

rf = data['LIBOR US 3 Month Total Return']

# ==========================================
# DEFINE STATED EXPOSURES
# ==========================================
stated_exposures = {
    'UncorrelatedMachine': ['S&P 500 Index', 'Russell 2000 Index', 'S&P Financials'],
    'MaxSharpe': ['Merrill Lynch Global High Yield'],
    'PureAlpha': ['S&P 500 Index'],
    'TrueValue': ['IFC Investable', 'EMM African Equities'],
    'PerfectHedge': ['MSCI EAFE'],
    'AllwaysNeutral': [],
    'MinRisk': ['Merrill Lynch Global High Yield'],
    'OptimumDiversification': ['GSCI', 'RTSI'],
    'MaxReturns': ['GSCI'],
    'MarketNeutral': []
}

# ==========================================
# ANALYTICS
# ==========================================
results_list = []

for strategy, factors in stated_exposures.items():
    # Setup excess returns
    excess_strat = data[strategy] - rf
    
    if len(factors) > 0:
        # Construct factor matrix (excess returns)
        factor_data = data[factors].subtract(rf, axis=0)
        X = sm.add_constant(factor_data)
        
        # Run OLS regression
        model = sm.OLS(excess_strat, X).fit()
        
        # Annualized alpha
        alpha = model.params['const'] * 12
        r2 = model.rsquared
         # Tracking error
        resid_vol = model.resid.std() * np.sqrt(12)
        
    else:
        # No stated exposure, model is mean return = alpha
        alpha = excess_strat.mean() * 12
        r2 = 0.0
        resid_vol = excess_strat.std() * np.sqrt(12)
        
    # Calculate information ratio
    info_ratio = alpha / resid_vol if resid_vol > 0 else 0
    
    results_list.append({
        'Strategy': strategy,
        'Alpha (Ann.)': alpha,
        'Tracking Error': resid_vol,
        'Info Ratio (Predictability)': info_ratio,
        'R-Squared': r2
    })

results_df = pd.DataFrame(results_list).set_index('Strategy')

# ==========================================
# VISUALIZATION
# ==========================================
plt.figure(figsize=(10, 6))
plt.scatter(results_df['Tracking Error'], results_df['Alpha (Ann.)'], color='blue', s=100, alpha=0.7)

for i, txt in enumerate(results_df.index):
    plt.annotate(txt, (results_df['Tracking Error'][i]+0.002, results_df['Alpha (Ann.)'][i]), fontsize=9)

plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
plt.xlabel('Tracking Error (Unexplained Volatility)', fontsize=12)
plt.ylabel('Annualized Alpha (Value Add)', fontsize=12)
plt.title('Manager Value Add vs. Predictability', fontsize=14)
plt.grid(True, linestyle=':', alpha=0.6)
plt.savefig('alpha_tracking_error.png')

# Output data
print(results_df)