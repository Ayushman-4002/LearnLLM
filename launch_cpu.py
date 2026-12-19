"""Start and supervise the two local LearnLLM CPU servers."""
import secrets
import os
import sys
import time
import json
import socket
import subprocess
import webbrowser
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request

ROOT = Path(__file__).resolve().parent
EXE = ROOT / 'inference_engine' / 'llama-server.exe'
MODEL = ROOT / 'models' / 'cpu' / 'Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
HTTP = build_opener(ProxyHandler({}))


def wait_ready(process, url, expected, timeout=300, api_key=None):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f'Server exited with code {process.returncode}.'
            )

        try:
            headers = {}

            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

            request = Request(url, headers=headers)

            with HTTP.open(request, timeout=2) as response:
                if json.load(response).get('status') == expected:
                    return

        except (OSError, ValueError):
            pass

        time.sleep(1)

    raise RuntimeError(f'Server did not become ready: {url}')

def main():
    import psutil
    for path in (EXE, MODEL):
        if not path.is_file():
            raise FileNotFoundError(path)
    for port in (8000, 8080):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', port))
    available = psutil.virtual_memory().available / 1024**3
    print(f'Available RAM: {available:.2f} GiB', flush=True)
    if available < 5:
        raise RuntimeError('Less than 5 GiB available RAM. Close other applications and retry.')

    
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')


    # Generate a temporary API key for this session
    api_key = secrets.token_urlsafe(32)

    # Pass authentication credentials to the local servers
    env["LLAMA_API_KEY"] = api_key
    env["LEARNLLM_API_KEY"] = api_key


    children = []
    try:
        print('Starting CPU inference engine...', flush=True)
        inference = subprocess.Popen([str(EXE), '-m', str(MODEL), '-ngl', '0', '-t', '4', '-c', '4096', '--parallel', '1', '--host', '127.0.0.1', '--port', '8080'], cwd=ROOT, env=env)
        children.append(inference)

        wait_ready(
            inference,
            'http://127.0.0.1:8080/health',
            'ok',
            api_key=api_key
        )


        
        print('Starting LearnLLM backend...', flush=True)
        backend = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'server_cpu:app', '--host', '127.0.0.1', '--port', '8000'], cwd=ROOT, env=env)
        children.append(backend)
        wait_ready(backend, 'http://127.0.0.1:8000/health', 'ready')
        webbrowser.open('http://127.0.0.1:8000')
        print('LearnLLM CPU mode ready. Press Ctrl+C to stop.', flush=True)
        while all(p.poll() is None for p in children):
            time.sleep(1)
        raise RuntimeError('A server stopped. Check the output above.')
    finally:
        for p in reversed(children):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nLearnLLM stopped.')
    except Exception as exc:
        print(f'LearnLLM startup/runtime error: {exc}', file=sys.stderr)
        sys.exit(1)
