import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE_API = "https://modelscope.cn/api/v1/models/AI-ModelScope/stable-diffusion-v1-4/repo/files"
BASE_RAW = "https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-4/resolve/master"
NEEDED_ROOT_FILES = ["model_index.json"]
NEEDED_DIRS = ["scheduler", "tokenizer", "text_encoder", "unet", "vae"]


def list_dir_files(subdir: str = "") -> list:
    params = {"Revision": "master"}
    if subdir:
        params["Root"] = subdir
    r = requests.get(BASE_API, params=params, timeout=20)
    r.raise_for_status()
    return r.json().get("Data", {}).get("Files", [])


def download_one(rel_path: str, out_dir: Path) -> None:
    dst = out_dir / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"  [skip] {rel_path} ({dst.stat().st_size} bytes)")
        return
    url = f"{BASE_RAW}/{rel_path}"
    tmp = dst.with_suffix(dst.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
        tmp.replace(dst)
        print(f"  [done] {rel_path} ({done / (1024**2):.2f} MiB)")


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "cache" / "sd-v1-4"
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = list(NEEDED_ROOT_FILES)
    for d in NEEDED_DIRS:
        for item in list_dir_files(d):
            if item.get("Type") == "blob":
                p = item["Path"]
                # Prefer .safetensors if present, or download .bin/.json/.txt
                if p.endswith(".msgpack") or p.endswith(".onnx") or p.endswith(".onnx_data"):
                    continue
                targets.append(p)

    # If both .safetensors and .bin exist in same folder, keep .safetensors only
    has_st = {str(Path(p).parent) for p in targets if p.endswith(".safetensors")}
    filtered = [
        p for p in targets
        if not (p.endswith(".bin") and str(Path(p).parent) in has_st)
    ]

    print(f"Downloading {len(filtered)} files to {out_dir}...")
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda p: download_one(p, out_dir), filtered))
    print("ModelScope SD 1.4 download complete.")


if __name__ == "__main__":
    main()
