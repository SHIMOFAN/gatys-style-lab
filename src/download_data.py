import datetime
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from PIL import Image

HEADERS = {
    "User-Agent": "DHU-GatysStyleLab/1.0 (Academic Course Experiment; contact: student@dhu.edu.cn)"
}

AIC_ARTWORKS = [
    {
        "key": "S1",
        "filename": "s1_hokusai_24645.jpg",
        "aic_id": 24645,
        "fallback_commons_title": "File:The_Great_Wave_off_Kanagawa.jpg",
    },
    {
        "key": "S2",
        "filename": "s2_seurat_27992.jpg",
        "aic_id": 27992,
        "fallback_commons_title": "File:A_Sunday_on_La_Grande_Jatte,_Georges_Seurat,_1884.jpg",
    },
    {
        "key": "S3",
        "filename": "s3_vangogh_28560.jpg",
        "aic_id": 28560,
        "fallback_commons_title": "File:Vincent van Gogh - The Bedroom - 1926.417 - Art Institute of Chicago.jpg",
    },
]

# Candidate landscape CC0 / Public Domain architectural photos on Wikimedia Commons
C1_COMMONS_CANDIDATES = [
    "File:Harvard_University_Widener_Library.jpg",
    "File:Nassau_Hall_Princeton_University.jpg",
    "File:Low_Memorial_Library_Columbia_University_2019.jpg",
    "File:Royce_Hall_UCLA_2018.jpg",
    "File:MIT_Building_10_and_Great_Dome.jpg",
]


def download_binary(url: str, out_path: Path, timeout: int = 45) -> None:
    resp = requests.get(url, headers=HEADERS, timeout=timeout, stream=True)
    resp.raise_for_status()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)


def get_image_size(path: Path) -> List[int]:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        return [rgb.width, rgb.height]


def fetch_aic_artwork(item: Dict[str, Any], raw_dir: Path) -> Optional[Dict[str, Any]]:
    aic_id = item["aic_id"]
    api_url = f"https://api.artic.edu/api/v1/artworks/{aic_id}"
    try:
        r = requests.get(api_url, headers=HEADERS, timeout=30)
        r.raise_for_status()
        payload = r.json()
        data = payload["data"]
        config = payload.get("config", {})
        iiif_base = config.get("iiif_url", "https://www.artic.edu/iiif/2")
        image_id = data.get("image_id")
        is_pd = bool(data.get("is_public_domain", False))
        if not image_id or not is_pd:
            return None

        img_url = f"{iiif_base}/{image_id}/full/843,/0/default.jpg"
        out_path = raw_dir / item["filename"]
        download_binary(img_url, out_path)
        w, h = get_image_size(out_path)
        return {
            "key": item["key"],
            "role": "style",
            "title": data.get("title", ""),
            "artist": data.get("artist_title") or data.get("artist_display", ""),
            "date_display": data.get("date_display", ""),
            "collection": "Art Institute of Chicago",
            "collection_id": str(aic_id),
            "source_api_url": api_url,
            "source_page_url": f"https://www.artic.edu/artworks/{aic_id}",
            "direct_image_url": img_url,
            "license": "Public Domain (CC0 / AIC is_public_domain=true)",
            "retrieved_date": datetime.date.today().isoformat(),
            "local_raw_path": f"data/raw/{item['filename']}",
            "original_size_wh": [w, h],
        }
    except Exception as exc:
        print(f"[WARN] AIC fetch failed for {aic_id}: {exc}")
        return None


def fetch_commons_file(file_title: str, out_path: Path) -> Optional[Dict[str, Any]]:
    api_url = "https://commons.wikimedia.org/w/api.php"
    params = {
        "action": "query",
        "titles": file_title,
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": 1280,
        "format": "json",
    }
    try:
        r = requests.get(api_url, params=params, headers=HEADERS, timeout=30)
        r.raise_for_status()
        pages = r.json().get("query", {}).get("pages", {})
        for page in pages.values():
            ii = page.get("imageinfo", [])
            if not ii:
                continue
            info = ii[0]
            thumb_url = info.get("thumburl") or info.get("url")
            if not thumb_url:
                continue
            ext = info.get("extmetadata", {})
            lic = ext.get("LicenseShortName", {}).get("value", "Unknown")
            artist_raw = ext.get("Artist", {}).get("value", "Unknown")
            artist = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", str(artist_raw))).strip()
            desc_url = info.get("descriptionurl", f"https://commons.wikimedia.org/wiki/{file_title}")
            download_binary(thumb_url, out_path)
            w, h = get_image_size(out_path)
            return {
                "title": file_title.replace("File:", "").replace("_", " "),
                "artist": artist,
                "collection": "Wikimedia Commons",
                "collection_id": file_title,
                "source_api_url": api_url,
                "source_page_url": desc_url,
                "direct_image_url": thumb_url,
                "license": lic,
                "retrieved_date": datetime.date.today().isoformat(),
                "original_size_wh": [w, h],
            }
    except Exception as exc:
        print(f"[WARN] Wikimedia Commons fetch failed for {file_title}: {exc}")
    return None


def fetch_landscape_c1(raw_dir: Path) -> Dict[str, Any]:
    out_path = raw_dir / "c1_content.jpg"
    for cand in C1_COMMONS_CANDIDATES:
        meta = fetch_commons_file(cand, out_path)
        if meta is None:
            continue
        w, h = meta["original_size_wh"]
        if w > h and w >= 600:
            meta["key"] = "C1"
            meta["role"] = "content"
            meta["local_raw_path"] = "data/raw/c1_content.jpg"
            return meta
    raise RuntimeError("Could not download a valid landscape C1 image from Wikimedia Commons.")


def write_sources_md(manifest: Dict[str, Any], out_path: Path) -> None:
    lines = [
        "# 实验二图像来源与版权登记表",
        "",
        f"获取日期：{manifest['retrieved_date']}",
        "",
        "| 编号 | 角色 | 作品/照片名称 | 作者/拍摄者 | 馆藏或图库编号 | 权利标识 | 原始尺寸 (W×H) | 本地路径 | 来源链接 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for item in manifest["images"]:
        w, h = item["original_size_wh"]
        artist_clean = re.sub(r"<[^>]+>", "", str(item.get("artist", ""))).replace("\n", " ")
        artist_clean = re.sub(r"\s+", " ", artist_clean).strip()
        if len(artist_clean) > 60:
            artist_clean = artist_clean[:57] + "..."
        lines.append(
            f"| {item['key']} | {item['role']} | {item['title']} | {artist_clean} | "
            f"{item['collection_id']} | {item['license']} | {w}×{h} | "
            f"`{item['local_raw_path']}` | {item['source_page_url']} |"
        )
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []

    print("Downloading C1 content image...")
    c1_meta = fetch_landscape_c1(raw_dir)
    records.append(c1_meta)
    print(f"  C1 saved: {c1_meta['title']} ({c1_meta['original_size_wh']})")

    for item in AIC_ARTWORKS:
        print(f"Downloading {item['key']} (AIC {item['aic_id']})...")
        meta = fetch_aic_artwork(item, raw_dir)
        if meta is None:
            print(f"  Falling back to Wikimedia Commons for {item['key']}...")
            out_path = raw_dir / item["filename"]
            meta = fetch_commons_file(item["fallback_commons_title"], out_path)
            if meta is None:
                raise RuntimeError(f"Failed to download {item['key']} from both AIC and Commons.")
            meta["key"] = item["key"]
            meta["role"] = "style"
            meta["local_raw_path"] = f"data/raw/{item['filename']}"
        records.append(meta)
        print(f"  {item['key']} saved: {meta['title']} ({meta['original_size_wh']})")

    manifest = {
        "retrieved_date": datetime.date.today().isoformat(),
        "images": records,
    }
    (root / "data" / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_sources_md(manifest, root / "data" / "SOURCES.md")
    print("Saved data/manifest.json and data/SOURCES.md")


if __name__ == "__main__":
    main()
