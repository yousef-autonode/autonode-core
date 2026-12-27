"""Proves that a GPU job can start on Modal and reach the model files. Costs about a cent."""

import modal

app = modal.App("autonode-connection-check")


@app.function(gpu="T4", timeout=120, max_containers=1, retries=0)
def check() -> str:
    import subprocess
    import urllib.request

    query = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
    gpu = subprocess.run(query, check=True, capture_output=True, text=True).stdout.strip()
    url = "https://huggingface.co/Qwen/Qwen3-4B/resolve/main/model-00001-of-00003.safetensors"
    request = urllib.request.Request(url, headers={"Range": "bytes=0-1023"})
    with urllib.request.urlopen(request, timeout=30) as response:
        received = len(response.read(1024))
    if received != 1024:
        raise RuntimeError(f"expected 1024 bytes of model file, received {received}")
    return f"GPU: {gpu}. Model files reachable."


@app.local_entrypoint()
def main() -> None:
    print(check.remote())
