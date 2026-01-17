import os
import sys
import subprocess

def run_ui():
    print("Launching UI...")
    # Get the path to ui.py
    current_dir = os.path.dirname(os.path.abspath(__file__))
    ui_path = os.path.join(current_dir, "ui.py")
    
    # Run streamlit
    cmd = [sys.executable, "-m", "streamlit", "run", ui_path]
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\nStopped.")
    except Exception as e:
        print(f"Error launching UI: {e}")

if __name__ == "__main__":
    run_ui()
