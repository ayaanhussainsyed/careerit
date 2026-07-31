"""Development entrypoint: `python run.py`.

Port 5002 keeps two neighbours clear: macOS AirPlay Receiver squats on 5000,
and agentit runs on 5001 — so both projects can be up at once.
"""
from app import create_app

app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5002, debug=True)
