import os
import subprocess
import sys

# Get the path to the frontend app
base_dir = os.path.dirname(os.path.abspath(__file__))
app_path = os.path.join(base_dir, "frontend", "app.py")

if __name__ == "__main__":
    print("-" * 50)
    print("🚀 MINDWATCH LAUNCHER")
    print(f"Target: {app_path}")
    print("-" * 50)
    print("Starting Streamlit service...")
    
    try:
        # We run this as a standard python command, NOT 'streamlit run app.py'
        subprocess.run([sys.executable, "-m", "streamlit", "run", app_path])
    except KeyboardInterrupt:
        print("\nStopping MindWatch...")
