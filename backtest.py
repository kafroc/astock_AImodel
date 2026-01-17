import pandas as pd
import numpy as np
import config
import buildmodel
import datetime
import joblib

class BacktestEngine:
    def __init__(self, config_data):
        self.config = config_data
        self.model = None
        self.capital = self.config.get('init_capital', 1000000)
        self.initial_capital = self.capital
        self.positions = [] # List of active positions (currently simplified to one stock at a time or loop per stock)
        self.trade_log = []
        self.stop_loss_pct = self.config.get('stop_loss_threshold', 0.1)
        self.stop_profit_pct = self.config.get('stop_profit_threshold', 0.1)
        self.max_hold_days = self.config.get('max_hold_days', 20)
        
    def load_model(self):
        model_path = self.config.get('model_path', 'stock_model.pkl')
        try:
            self.model = joblib.load(model_path)
            print(f"Model loaded from {model_path}")
        except:
            print("Model not found. Please train first.")
            
    def run_backtest(self, symbol):
        # 1. Get Data
        df = buildmodel.get_stock_data(symbol)
        if df is None:
            return
            
        df = buildmodel.calculate_technical_indicators(df)
        
        # Filter for backtest years
        years = self.config.get('backtest_year', 3)
        start_date = pd.Timestamp.now() - pd.DateOffset(years=years)
        df = df[df['Date'] >= start_date].reset_index(drop=True)
        
        if df.empty:
            print("No data for backtest period.")
            return

        # 2. Iterate
        # Need features for prediction
        # We simulate: At Close of Day i, we run model. If Buy, we Buy at Open of Day i+1.
        
        features = ['Close', 'MA5', 'MA10', 'MA20', 'MA60', 'MACD_Diff', 'MACD_Dea', 'MACD_Hist', 'RSI', 'Volatility']
        
        holding = False
        entry_price = 0
        entry_date = None
        entry_qty = 0
        days_held = 0
        
        print(f"Starting backtest on {symbol}...")
        
        for i in range(len(df) - 1):
            curr_row = df.iloc[i]
            next_row = df.iloc[i+1] # The day we execute (Buy/Sell/Check Stops)
            
            current_date = curr_row['Date']
            
            # --- MANAGE EXISTING POSITION ---
            if holding:
                days_held += 1
                
                # Check for Limit Down on Open (Approximate: Open <= PrevClose * 0.905)
                # If Limit Down, we CANNOT Sell (assuming force sell logic fails)
                is_limit_down = next_row['Open'] <= curr_row['Close'] * 0.905
                
                sell_signal = False
                sell_reason = ""
                sell_price = next_row['Open'] # Default sell at Open
                
                # 1. Stop Loss Logic
                # Check Low. If Low touches Stop Loss price, did it happen?
                # Conservative: If Open < SL, we sold at Open (Gap down). If Open > SL but Low < SL, we sold at SL price.
                sl_price = entry_price * (1 - self.stop_loss_pct)
                tp_price = entry_price * (1 + self.stop_profit_pct)
                
                # Check Low against SL
                if next_row['Low'] <= sl_price:
                    sell_signal = True
                    sell_reason = "Stop Loss"
                    # Execution Price logic
                    if next_row['Open'] < sl_price:
                        sell_price = next_row['Open'] # Gapped down
                    else:
                        sell_price = sl_price
                
                # 2. Stop Profit Logic (if not SL)
                elif next_row['High'] >= tp_price:
                    sell_signal = True
                    sell_reason = "Stop Profit"
                    if next_row['Open'] > tp_price:
                        sell_price = next_row['Open'] # Gapped up
                    else:
                        sell_price = tp_price
                        
                # 3. Model Logic (Sell signal?) - Current requirement mostly implies model gives "Buy" advice. 
                # If model says "Don't Buy" (Label 0), does it mean Sell? 
                # "Model returns whether to buy or if bought stock should be sold" -> implying model output is hold status.
                # Simplification: If predict 0, sell.
                else: 
                     # Make prediction based on current day features to decide for tomorrow
                     # Wait, if we are at day i+1 (next_row), we already own it. 
                     # Should we re-evaluate at day i close? Yes.
                     # At day i close (curr_row), prediction was made.
                     X_curr = curr_row[features].values.reshape(1, -1)
                     pred = self.model.predict(X_curr)[0]
                     if pred == 0:
                         sell_signal = True
                         sell_reason = "Model Signal"
                         sell_price = next_row['Open']

                # 4. Max Hold Days
                if days_held >= self.max_hold_days and not sell_signal:
                    sell_signal = True
                    sell_reason = "Time Expired"
                    sell_price = next_row['Open']
                
                # EXECUTE SELL
                if sell_signal:
                    # Check Limit Down constraint
                    if is_limit_down:
                        # Cannot sell! Stuck.
                        # print(f"Limit down on {next_row['Date']}, cannot sell.")
                        pass
                    else:
                        # Execute Sell
                        revenue = sell_price * entry_qty
                        profit = revenue - (entry_price * entry_qty)
                        profit_pct = (sell_price - entry_price) / entry_price
                        
                        self.capital += revenue
                        
                        self.trade_log.append({
                            "Symbol": symbol,
                            "Buy Date": entry_date,
                            "Buy Price": entry_price,
                            "Sell Date": next_row['Date'],
                            "Sell Price": sell_price,
                            "Profit": profit,
                            "Profit %": profit_pct,
                            "Days Held": days_held,
                            "Reason": sell_reason
                        })
                        
                        holding = False
                        entry_qty = 0
                        days_held = 0
            
            # --- OPEN NEW POSITION ---
            if not holding:
                # Predict using Day i data
                X_curr = curr_row[features].values.reshape(1, -1)
                pred = self.model.predict(X_curr)[0]
                
                if pred == 1:
                    # Buy at Day i+1 Open
                    # Check Limit Up? (Open >= Close * 1.095). Cannot buy.
                    if next_row['Open'] < curr_row['Close'] * 1.095:
                        entry_price = next_row['Open']
                        entry_date = next_row['Date']
                        # Buy max possible
                        entry_qty = self.capital // entry_price
                        # Must have at least 100 shares
                        entry_qty = (entry_qty // 100) * 100
                        
                        if entry_qty > 0:
                            cost = entry_qty * entry_price
                            self.capital -= cost
                            holding = True
                            days_held = 0
    
    def get_statistics(self):
        if not self.trade_log:
            return {
                "Total Trades": 0,
                "Win Rate": 0.0,
                "ROI": 0.0,
                "Avg Duration": 0.0
            }
            
        df_log = pd.DataFrame(self.trade_log)
        total_trades = len(df_log)
        wins = len(df_log[df_log['Profit'] > 0])
        win_rate = wins / total_trades if total_trades > 0 else 0
        
        roi = (self.capital - self.initial_capital) / self.initial_capital
        avg_duration = df_log['Days Held'].mean()
        
        return {
            "Total Trades": total_trades,
            "Win Rate": win_rate,
            "ROI": roi,
            "Avg Duration": avg_duration,
            "Capital": self.capital
        }

    def predict_future(self, symbol):
         # Predict for tomorrow using the absolutely latest data
         df = buildmodel.get_stock_data(symbol)
         if df is None or df.empty:
             return "No data"
         
         df = buildmodel.calculate_technical_indicators(df)
         action, prob = buildmodel.predict_next_action(self.model, df)
         last_date = df.iloc[-1]['Date']
         
         res = f"Date: {last_date.date()}\nPrediction: {'BUY/HOLD' if action == 1 else 'SELL/WAIT'}\nConfidence: {prob:.2f}"
         return res

if __name__ == "__main__":
    cfg = config.load_config()
    engine = BacktestEngine(cfg)
    engine.load_model()
    engine.run_backtest(cfg['target_stock_code'])
    print(engine.get_statistics())
