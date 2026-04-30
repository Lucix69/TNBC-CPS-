# run.py - Run both server and client with a single command
import subprocess
import time
import sys
import os
import requests

SERVER_URL = "http://127.0.0.1:8000"
SERVER_PORT = 8000

def wait_for_server(max_retries=30, delay=1):
    """Wait for server to be ready (socket first, then HTTP)."""
    import socket
    print("Waiting for server to start...")
    for i in range(max_retries):
        try:
            # Prefer socket check (works even if HTTP is restricted)
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(2)
            sock.connect(("127.0.0.1", SERVER_PORT))
            sock.close()
            # Then confirm HTTP
            r = requests.get(f"{SERVER_URL}/tools", timeout=5)
            if r.status_code == 200:
                print("✓ Server is ready!")
                return True
        except Exception:
            pass

        if i % 5 == 0:
            print(f"  Waiting... ({i}/{max_retries})")
        time.sleep(delay)

    return False

def main():
    print("=" * 60)
    print("Starting WSI-MCP Server and Client")
    print("=" * 60)

    # Start server (DO NOT capture stdout/stderr)
    print("\n[1/2] Starting FastAPI server...")
    server_process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "server:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(SERVER_PORT),
        ],
        cwd=os.getcwd()
    )

    # Give the server time to bind and start
    time.sleep(5)
    if not wait_for_server():
        print("(Could not verify server from this process; continuing anyway.)")

    # Run client
    print("\n[2/2] Running client...")
    print("-" * 60)
    try:
        result = subprocess.run(
            [sys.executable, "client.py"],
            cwd=os.getcwd()
        )
        exit_code = result.returncode
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        exit_code = 1
    finally:
        print("\n" + "-" * 60)
        print("Stopping server...")
        server_process.terminate()
        try:
            server_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_process.kill()
        print("Server stopped.")

    return exit_code

if __name__ == "__main__":
    sys.exit(main())
