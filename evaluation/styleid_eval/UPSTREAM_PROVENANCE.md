# StyleID Evaluation Upstream Provenance

- Source repository: https://github.com/jiwoogit/StyleID
- Pinned commit: `d4ea655dc1f7b19e0eac9553ad087132d18bb96f`
- Vendored files from `evaluation/`:
  - `eval_artfid.py`
  - `image_metrics.py`
  - `inception.py`
  - `net.py`
  - `utils.py`
- Purpose: Quantitative evaluation of `LPIPS` (AlexNet), `CFSD` (`PatchSimi` at VGG19 `relu3_1` idx 11), `FID_art`, and `ArtFID` (`--mode art_fid --content_metric lpips`).
