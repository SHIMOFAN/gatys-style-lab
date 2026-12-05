import datetime
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import requests
from PIL import Image

HEADERS = {
    "User-Agent": "DHU-GatysStyleLab/1.0 (Academic Course Experiment; contact: student@dhu.edu.cn)"
}


def download_coco_val2017(out_dir: Path, count: int = 10, seed: int = 2026) -> List[Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    candidate_ids = [rng.randint(1, 581929) for _ in range(2500)]
    seen = set()
    unique_ids = []
    for cid in candidate_ids:
        if cid not in seen:
            seen.add(cid)
            unique_ids.append(cid)

    def probe_id(img_id: int):
        url = f"http://images.cocodataset.org/val2017/{img_id:012d}.jpg"
        try:
            r = requests.head(url, headers=HEADERS, timeout=2.5)
            if r.status_code == 200:
                return img_id, url
        except Exception:
            pass
        return None

    valid_urls = []
    ex = ThreadPoolExecutor(max_workers=64)
    try:
        for batch_start in range(0, len(unique_ids), 250):
            batch = unique_ids[batch_start : batch_start + 250]
            futures = [ex.submit(probe_id, cid) for cid in batch]
            for fut in as_completed(futures):
                res = fut.result()
                if res is not None:
                    valid_urls.append(res)
            if len(valid_urls) >= count + 6:
                break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    valid_urls.sort(key=lambda x: x[0])

    session = requests.Session()
    session.headers.update(HEADERS)

    records: List[Dict[str, Any]] = []
    for img_id, url in valid_urls:
        if len(records) >= count:
            break
        try:
            resp = session.get(url, timeout=15)
            if resp.status_code != 200:
                continue
            with Image.open(BytesIO(resp.content)) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                if w < 400 or h < 300:
                    continue
                arr = np.asarray(rgb, dtype=np.float32)
                if float(np.abs(arr[:, :, 0] - arr[:, :, 1]).mean()) < 2.0:
                    continue
                idx = len(records) + 1
                fname = f"coco_{idx:02d}_{img_id:012d}.jpg"
                save_path = out_dir / fname
                save_path.write_bytes(resp.content)
                records.append(
                    {
                        "key": f"COCO_{idx:02d}",
                        "coco_id": img_id,
                        "source_url": url,
                        "dataset": "MS-COCO val2017 (Lin et al., ECCV 2014)",
                        "license": "COCO Terms of Use / Flickr CC",
                        "original_size_wh": [w, h],
                        "local_raw_path": f"data/coco_wikiart/content/{fname}",
                        "retrieved_date": datetime.date.today().isoformat(),
                    }
                )
                print(f"  [COCO {idx:02d}/{count}] id={img_id:012d} ({w}x{h})")
        except Exception:
            continue

    if len(records) < count:
        raise RuntimeError(f"Only downloaded {len(records)}/{count} COCO images.")
    return records


def download_wikiart_pd(out_dir: Path, count: int = 5, seed: int = 2026) -> List[Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    api_url = (
        "https://www.wikiart.org/en/App/Painting/MostViewedPaintings"
        "?offset=0&quantity=100&limit=100&randomSeed=2026&json=2"
    )
    r = requests.get(api_url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    items = r.json()

    # Filter for public-domain works (year <= 1925) and distinct artists
    candidates = []
    seen_artists = set()
    for it in items:
        year = it.get("completitionYear")
        artist = (it.get("artistName") or "").strip()
        img_url = it.get("image")
        if not year or not artist or not img_url:
            continue
        try:
            y_int = int(year)
        except Exception:
            continue
        if y_int > 1925 or artist in seen_artists:
            continue
        seen_artists.add(artist)
        candidates.append(it)

    rng = random.Random(seed)
    rng.shuffle(candidates)

    records: List[Dict[str, Any]] = []
    for it in candidates:
        if len(records) >= count:
            break
        img_url = it["image"]
        try:
            resp = requests.get(img_url, headers=HEADERS, timeout=25)
            if resp.status_code != 200:
                continue
            with Image.open(BytesIO(resp.content)) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                if min(w, h) < 400:
                    continue
                idx = len(records) + 1
                pid = str(it.get("id", idx))
                fname = f"wikiart_{idx:02d}_{pid}.jpg"
                save_path = out_dir / fname
                save_path.write_bytes(resp.content)
                records.append(
                    {
                        "key": f"WIKI_{idx:02d}",
                        "wikiart_id": pid,
                        "title": (it.get("title") or "").strip(),
                        "artist": (it.get("artistName") or "").strip(),
                        "year": int(it["completitionYear"]),
                        "source_url": f"https://www.wikiart.org{it.get('paintingUrl', '')}",
                        "direct_image_url": img_url,
                        "dataset": "WikiArt (Tan et al., TIP 2019)",
                        "license": "Public domain (completed <= 1925)",
                        "original_size_wh": [w, h],
                        "local_raw_path": f"data/coco_wikiart/style/{fname}",
                        "retrieved_date": datetime.date.today().isoformat(),
                    }
                )
                print(
                    f"  [WikiArt {idx:02d}/{count}] {it.get('artistName')} - {it.get('title')} ({it.get('completitionYear')}, {w}x{h})"
                )
        except Exception:
            continue

    if len(records) < count:
        raise RuntimeError(f"Only downloaded {len(records)}/{count} WikiArt images.")
    return records


def write_sources_md(manifest: Dict[str, Any], out_path: Path) -> None:
    lines = [
        "# MS-COCO (10) × WikiArt (5) 扩展数据集来源登记",
        "",
        f"获取日期：{manifest['retrieved_date']}",
        "",
        "## 内容图像：MS-COCO `val2017`（10 张）",
        "",
        "| 编号 | COCO ID | 原始尺寸 (W×H) | 本地路径 | 来源链接 |",
        "|---|---|---|---|---|",
    ]
    for c in manifest["content"]:
        w, h = c["original_size_wh"]
        lines.append(
            f"| {c['key']} | `{c['coco_id']:012d}` | {w}×{h} | `{c['local_raw_path']}` | {c['source_url']} |"
        )
    lines.extend(
        [
            "",
            "## 风格图像：WikiArt 公版画作（5 张）",
            "",
            "| 编号 | 作品名 | 作者 | 年份 | 原始尺寸 (W×H) | 本地路径 | 来源链接 |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for s in manifest["style"]:
        w, h = s["original_size_wh"]
        lines.append(
            f"| {s['key']} | {s['title']} | {s['artist']} | {s['year']} | {w}×{h} | `{s['local_raw_path']}` | {s['source_url']} |"
        )
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    base = root / "data" / "coco_wikiart"
    print("Downloading 10 MS-COCO val2017 content images...")
    coco_recs = download_coco_val2017(base / "content", count=10, seed=2026)
    print("Downloading 5 WikiArt public-domain style images...")
    wiki_recs = download_wikiart_pd(base / "style", count=5, seed=2026)

    manifest = {
        "retrieved_date": datetime.date.today().isoformat(),
        "seed": 2026,
        "content": coco_recs,
        "style": wiki_recs,
    }
    (base / "manifest_10x5.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_sources_md(manifest, base / "SOURCES_10x5.md")
    print("Saved data/coco_wikiart/manifest_10x5.json and SOURCES_10x5.md")


if __name__ == "__main__":
    main()
