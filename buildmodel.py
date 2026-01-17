import akshare as ak
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os
import datetime
import config

def get_stock_data(symbol, start_date="20100101", end_date="20300101"):
    """
    Fetch stock data using akshare.
    symbol: "600519"
    """
    print(f"Fetching data for {symbol}...")
    try:
        # A-share historical data
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date=start_date, end_date=end_date, adjust="qfq")
        if df.empty:
            print(f"Warning: No data found for {symbol}")
            return None
        
        # Standardize columns
        # Akshare returns: 日期, 开盘, 收盘, 最高, 最低, 成交量, ...
        rename_map = {
            "日期": "Date",
            "开盘": "Open",
            "收盘": "Close",
            "最高": "High",
            "最低": "Low",
            "成交量": "Volume"
        }
        df = df.rename(columns=rename_map)
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').reset_index(drop=True)
        return df[['Date', 'Open', 'Close', 'High', 'Low', 'Volume']]
    except Exception as e:
        print(f"Error fetching data for {symbol}: {e}")
        return None

def calculate_technical_indicators(df):
    """
    Calculate MA, MACD, RSI, Volatility (StdDev)
    """
    df = df.copy()
    
    # MA
    for ma in [5, 10, 20, 60]:
        df[f'MA{ma}'] = df['Close'].rolling(window=ma).mean()
        
    # MACD
    # EMA12, EMA26
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD_Diff'] = ema12 - ema26
    df['MACD_Dea'] = df['MACD_Diff'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = 2 * (df['MACD_Diff'] - df['MACD_Dea'])
    
    # RSI (14)
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # Volatility (20 days std dev of returns)
    df['Returns'] = df['Close'].pct_change()
    df['Volatility'] = df['Returns'].rolling(window=20).std()
    
    df = df.dropna()
    return df

def create_labels(df, stop_profit, stop_loss, max_hold_days):
    """
    Label 1 if able to hit stop_profit before stop_loss within max_hold_days.
    """
    labels = []
    
    # Need to look ahead
    # For each day i, look at i+1 to i+max_hold_days
    
    closes = df['Close'].values
    highs = df['High'].values
    lows = df['Low'].values
    
    n = len(df)
    
    for i in range(n):
        if i + 1 >= n:
            labels.append(0)
            continue
            
        entry_price = closes[i] # Assume buy at close (or next open? Simplified to close analysis)
        # Actually in backtest we usually buy next open. But purely for trend prediction, let's look forward from 'tomorrow'
        
        # Let's say we make decision at day i close. We enter at day i+1 Open or Close?
        # Requirement says "Predict best buy point".
        # Let's verify if buying at Day i+1 Open yields profit.
        
        # Proper lookahead:
        # Check window [i+1, i+max_hold_days]
        end_idx = min(i + 1 + max_hold_days, n)
        
        max_price = -1.0
        min_price = 999999.0
        
        hit_profit = False
        hit_loss = False
        
        # Determine success
        # Simple logic: If High > Entry * (1+TP) comes before Low < Entry * (1-SL)
        # We need minute-level data for precise sequence, but with daily:
        # If Low < SL first? we don't know sequence within the day.
        # Conservative: If Low < SL on the same day High > TP, assume stopped out first?
        # Or just: if any day Low < SL, it's a fail?
        
        found_day_index = -1
        
        # Look forward
        for j in range(i + 1, end_idx):
            current_low = lows[j]
            current_high = highs[j]
            
            # Check stops relative to Entry Price (Close[i])
            if current_low <= entry_price * (1 - stop_loss):
                hit_loss = True
                break
            
            if current_high >= entry_price * (1 + stop_profit):
                hit_profit = True
                break
        
        if hit_profit and not hit_loss:
            labels.append(1)
        else:
            labels.append(0)
            
    df['Label'] = labels
    return df

def train_model(config_data):
    rebuild = config_data.get('rebuild_model', False)
    model_path = config_data.get('model_path', 'stock_model.pkl')
    
    if not rebuild and os.path.exists(model_path):
        print("Loading existing model...")
        return joblib.load(model_path)
    
    print("Training new model...")
    target_stocks = str(config_data.get('target_stock_code', '600519')).split(';')
    
    all_data = []
    
    for code in target_stocks:
        code = code.strip()
        data = get_stock_data(code)
        if data is not None:
             # Calculate indicators
            data = calculate_technical_indicators(data)
            # Label
            data = create_labels(data, 
                                 config_data.get('stop_profit_threshold', 0.1), 
                                 config_data.get('stop_loss_threshold', 0.1),
                                 config_data.get('max_hold_days', 20))
            all_data.append(data)
    
    if not all_data:
        print("No training data available.")
        return None
        
    full_df = pd.concat(all_data).dropna()
    
    features = ['Close', 'MA5', 'MA10', 'MA20', 'MA60', 'MACD_Diff', 'MACD_Dea', 'MACD_Hist', 'RSI', 'Volatility']
    X = full_df[features]
    y = full_df['Label']
    
    if len(y) < 100:
        print("Not enough data to train.")
        return None
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    print("Model Performance on Test Set:")
    print(classification_report(y_test, y_pred))
    
    joblib.dump(clf, model_path)
    print(f"Model saved to {model_path}")
    return clf

def predict_next_action(model, df_current):
    """
    Predict probability for the next day using the latest data row.
    df_current: DataFrame with indicators calculated, we take the last row.
    """
    features = ['Close', 'MA5', 'MA10', 'MA20', 'MA60', 'MACD_Diff', 'MACD_Dea', 'MACD_Hist', 'RSI', 'Volatility']
    
    # Ensure columns exist
    for f in features:
        if f not in df_current.columns:
            return 0, 0.0 # Cannot predict
            
    last_row = df_current.iloc[[-1]][features]
    prob = model.predict_proba(last_row)[0][1] # Probability of Class 1
    
    # Define a threshold, e.g., 0.5 or higher for 'Buy' confidence
    action = 1 if prob > 0.5 else 0
    return action, prob

if __name__ == "__main__":
    cfg = config.load_config()
    model = train_model(cfg)
