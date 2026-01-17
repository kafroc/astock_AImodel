import streamlit as st
import pandas as pd
import config
import buildmodel
import backtest
import json
import os

st.set_page_config(page_title="AI Stock Trading System", layout="wide")

def save_config_ui(cfg):
    config.save_config(cfg)
    st.success("Configuration saved!")

def main():
    st.title("📈 AI Model Stock Trading System")
    
    cfg = config.load_config()
    
    tab1, tab2, tab3 = st.tabs(["⚙️ Configuration", "🧠 Model Training", "🚀 Backtest & Prediction"])
    
    # --- TAB 1: CONFIGURATION ---
    with tab1:
        st.header("System Configuration")
        
        with st.form("config_form"):
            col1, col2 = st.columns(2)
            with col1:
                target_stock = st.text_input("Target Stock Code (split by ;)", value=cfg.get("target_stock_code", "600519"))
                backtest_year = st.number_input("Backtest Years", value=cfg.get("backtest_year", 3))
                init_capital = st.number_input("Initial Capital", value=cfg.get("init_capital", 1000000))
                model_path = st.text_input("Model Path", value=cfg.get("model_path", "stock_model.pkl"))
            
            with col2:
                rebuild_model = st.checkbox("Rebuild Model?", value=cfg.get("rebuild_model", False))
                stop_loss = st.number_input("Stop Loss Threshold (0.1 = 10%)", value=cfg.get("stop_loss_threshold", 0.10), step=0.01)
                stop_profit = st.number_input("Stop Profit Threshold (0.1 = 10%)", value=cfg.get("stop_profit_threshold", 0.10), step=0.01)
                max_hold_days = st.number_input("Max Hold Days", value=cfg.get("max_hold_days", 20))
                
            submit = st.form_submit_button("Save Configuration")
            
            if submit:
                new_cfg = {
                    "rebuild_model": rebuild_model,
                    "target_stock_code": target_stock,
                    "backtest_year": backtest_year,
                    "stop_loss_threshold": stop_loss,
                    "stop_profit_threshold": stop_profit,
                    "model_path": model_path,
                    "init_capital": init_capital,
                    "max_hold_days": max_hold_days
                }
                save_config_ui(new_cfg)
                # Reload to ensure consistency
                cfg = new_cfg
                
    # --- TAB 2: MODEL TRAINING ---
    with tab2:
        st.header("AI Model Management")
        st.write(f"Current Model Path: `{cfg.get('model_path')}`")
        
        if st.button("Train Model Now"):
            with st.spinner("Training model... This may take a while."):
                model = buildmodel.train_model(cfg)
                if model:
                    st.success("Model trained successfully!")
                else:
                    st.error("Model training failed. Check logs or data availability.")

    # --- TAB 3: BACKTEST ---
    with tab3:
        st.header("Backtest & Verification")
        
        stock_to_test = st.selectbox("Select Stock to Backtest", options=cfg.get("target_stock_code", "").split(";"))
        
        if st.button("Start Backtest"):
            engine = backtest.BacktestEngine(cfg)
            engine.load_model()
            
            with st.spinner(f"Running backtest on {stock_to_test}..."):
                engine.run_backtest(stock_to_test)
                stats = engine.get_statistics()
                
                # Layout metrics
                st.subheader("Performance Metrics")
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Total Trades", stats['Total Trades'])
                m1.metric("Win Rate", f"{stats['Win Rate']*100:.1f}%")
                m3.metric("ROI", f"{stats['ROI']*100:.2f}%")
                m4.metric("Avg Duration (Days)", f"{stats['Avg Duration']:.1f}")
                m5.metric("Final Capital", f"{stats['Capital']:,.0f}")
                
                # Trade Log
                st.subheader("Trade Log")
                if engine.trade_log:
                    df_log = pd.DataFrame(engine.trade_log)
                    # Format
                    df_log['Buy Date'] = pd.to_datetime(df_log['Buy Date']).dt.date
                    df_log['Sell Date'] = pd.to_datetime(df_log['Sell Date']).dt.date
                    df_log['Profit %'] = df_log['Profit %'].apply(lambda x: f"{x*100:.2f}%")
                    df_log['Profit'] = df_log['Profit'].apply(lambda x: f"{x:,.2f}")
                    st.dataframe(df_log)
                else:
                    st.info("No trades executed.")
                
                # Future Prediction
                st.subheader("🔮 Future Prediction (Next Trading Day)")
                prediction = engine.predict_future(stock_to_test)
                st.text(prediction)

if __name__ == "__main__":
    main()
