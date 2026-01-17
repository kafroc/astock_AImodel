import json
import os

CONFIG_FILE = 'config.json'

DEFAULT_CONFIG = {
    "rebuild_model": False,
    "target_stock_code": "600519",  # Example: Kweichow Moutai
    "backtest_year": 2,
    "stop_loss_threshold": 0.05,
    "stop_profit_threshold": 0.10,
    "model_path": "stock_model.pkl",
    "init_capital": 1000000,
    "max_hold_days": 22
}

def load_config():
    if not os.path.exists(CONFIG_FILE):
        save_config(DEFAULT_CONFIG)
        return DEFAULT_CONFIG
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading config: {e}. Using defaults.")
        return DEFAULT_CONFIG

def save_config(config_data):
    try:
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, indent=4, ensure_ascii=False)
    except Exception as e:
        print(f"Error saving config: {e}")

# Initialize config file if not present
if __name__ == "__main__":
    cfg = load_config()
    print("Current Config:", cfg)
