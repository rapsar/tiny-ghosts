# Legacy v1 audit (Phase 1)

Date: 2026-12-19.  Source: `legacy-v1` branch (identical to `main` at commit
`8cb91b2` before v2 work began).  The working tree was clean; no uncommitted
changes existed, so nothing needed preserving beyond the branch itself.

## Files inspected

- `pre/mat/calculateImagesStats.m` — MATLAB statistics
- `pre/calculate_image_stats.py` — Python port of the above
- `pre/mat/sort_images_from_imstats.m` — MATLAB classification
- `pre/sort_pictures_from_imstats.py` — Python classification
- `pre/organize_pictures.py` — filename/date organization
- `README.md` — pipeline description

## Legacy statistics definitions

| Quantity | Definition | Notes |
|---|---|---|
| File selection | `*DSCF*.JPG` in folder or immediate subfolders | v2 scans all configured extensions recursively |
| ROI crop | first 1280 rows (`im(1:1280,:,:)`, comment: "remove bottom banner") | v2 default reproduces this; configurable |
| Channel | red channel only | v2 default is per-pixel max(R,G,B); red-channel stats always kept for comparison |
| mean / std / max | of red channel over ROI | Python uses `ddof=0` claiming to match MATLAB — **discrepancy**: MATLAB `std()` defaults to N-1 normalization, so legacy Python std ≠ legacy MATLAB std |
| grayscale flag | exact `red == green` everywhere | v2 keeps this as `legacy_is_grayscale` and adds continuous chromaticity |
| dtype | Python casts red channel to float64 | v2 avoids full-image float64 (histogram-based stats) |

## Legacy classification thresholds (both MATLAB and Python)

```
min_max_brightness = 50     # null if max_red < 50
max_avg_brightness = 8      # dark requires avg_red < 8
max_s_m_threshold  = 0.25   # dark requires std_red/avg_red < 0.25
```

Rules:
- `null`  : max_red < 50
- `days`  : not null AND not grayscale (color ⇒ day)
- `dark`  : avg_red < 8 AND std/mean < 0.25 AND not null AND not days
- `dusk`  : everything else

Legacy behavior copied/moved files into category folders; v2 stores
classifications in SQLite and never touches originals.

## Implications for v2

1. The v1 null threshold (50, red channel) is not conservative for faint
   flashes; v2 defaults lower and makes it configurable.
2. v1 "days = color" rule is replaced by brightness + chromaticity rules
   (color is evidence, not the sole criterion).
3. v1 std/mean ratio is replaced by robust statistics (median, MAD,
   percentiles) stored per image.
4. The MATLAB/Python std discrepancy (ddof) is documented; v2 uses
   population std (ddof=0) everywhere and records the definition.
5. v1 computed only 4 scalars; v2 stores a full 256-bin histogram plus
   ~30 scalars per image so thresholds can be re-investigated without
   re-decoding.

## Banner cropping conventions in v1 (added 2026-12-20)

v1 cropped the burned-in timestamp banner in three places, with two
distinct conventions:

1. `pre/calculate_image_stats.py` / `pre/mat/calculateImagesStats.m`
   (statistics path): keep the **top 1280 rows** (absolute crop,
   `arr[:1280]` / `im(1:1280,:,:)`).
2. `dsk/api/dsk-hf-api-folder.py` (DeepSeek/Janus path): **drop the bottom
   160 pixels** (`bottom_banner_height = 160`,
   `img.crop((0, 0, width, height - 160))`).
3. `gpt/tg_gpt_preprocess_image.py` (active GPT/VLM path, 02/2025) and
   `gpt/deprecated/tg-vis-gpt.py`: fixed **1280-px band with 140-px bottom
   margin** — `crop_height=1280`, `bottom_margin=140`,
   `top_margin = height - 1280 - 140`.  For 1440-row images this keeps rows
   20..1300; for 2560-row images it keeps the *middle* band 1140..2420.
   So v1's stats path and VLM path cropped differently.

Empirical verification on Wakefield Springs night frames (2560x1440,
2026-12-19/20): the burned-in timestamp text occupies roughly the bottom
140 rows (rows ~1300-1400: mean 45-60, max 255, 17-23% of pixels >100).
Without cropping, banner text sets max_intensity=255 and yields ~37 false
"signal" connected components per frame.  The v1 dsk value
`bottom_banner_height = 160` matches this measurement (140 + margin).

v2 equivalents (per-deployment config):
- v1 stats convention  -> `roi.mode = "top_rows", top_rows = 1280` (v2 default)
- v1 dsk convention    -> `roi.mode = "full", drop_bottom_rows = 160`
                          (used in config/wakefield-springs.toml)
- v1 GPT middle-band   -> `roi.mode = "box", box = [0, h-1420, w, h-140]`
                          (expressible; add a preset if a 2560px deployment
                          needs it)

v1's VLM path also applied dilation + contrast enhancement before patching
(`enhance_image`) — relevant for the future Decisions-API stage, not for
statistics.
