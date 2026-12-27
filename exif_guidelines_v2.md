# EXIF Forensics Module — Guidelines v2
# ExifTool-based approach

---

## Why ExifTool over Pillow

Pillow's `_getexif()` reads only the standard EXIF IFD block — roughly 30–40 fields.
ExifTool reads the full metadata tree of a JPEG or PNG:

| Source         | Pillow | ExifTool |
|----------------|--------|----------|
| EXIF IFD       | ✓      | ✓        |
| XMP namespaces | ✗      | ✓        |
| IPTC           | ✗      | ✓        |
| ICC Profile    | ✗      | ✓        |
| Maker Notes    | ✗      | ✓        |
| Composite      | ✗      | ✓ (computed) |
| Adobe APP14    | ✗      | ✓        |
| PNG chunks     | ✗      | ✓        |

The Canon 6D output already demonstrated this — the Lightroom edit history, firmware
version, lens serial number, and shutter count are all invisible to Pillow.

ExifTool command used in the module:

```bash
exiftool -j -a -u -g1 <image>
#   -j  : JSON output
#   -a  : allow duplicate tags
#   -u  : include unknown tags
#   -g1 : group by metadata source (IFD0, ExifIFD, XMP-xmp, Canon, ...)
```

The `-g1` output is a nested dict. The module flattens it into `"Group:Tag"` pairs
before analysis so all three layers can query by canonical key.

---

## What ExifTool unlocks: new forensic signals

### XMP History (XMP-xmpMM)

The most powerful new signal. XMP-xmpMM records every software that modified the
file, with timestamps and instance IDs. Real camera photos processed in Lightroom
show a chain like:

```
HistoryAction:        ['derived', 'saved']
HistorySoftwareAgent: 'Adobe Photoshop Lightroom Classic 14.3.1'
HistoryWhen:          '2025:09:21 12:16:15-03:00'
PreservedFileName:    '_MG_6917.JPG'
OriginalDocumentID:   'FA9CD75A1C20F7C72E59661A3CADEB77'
```

AI-generated images either have no XMP history or a single entry from the export
tool. The `PreservedFileName` field is particularly valuable: real camera files have
camera-native names (`_MG_6917.JPG`, `DSC_0042.NEF`, `DSCF3211.RAF`).
An AI image exported from a generator rarely has a camera-format filename preserved.

Forensic tests:
- `PreservedFileName` matches camera naming convention → lower suspicion
- `PreservedFileName` is random/uuid-like → add to suspicion
- `OriginalDocumentID` present and matches `DocumentID` → consistent chain
- XMP history absent on a JPEG with Lightroom `Software` field → inconsistency

### Maker Notes (Canon, Nikon, Sony, etc.)

Camera manufacturers embed proprietary metadata blocks that are essentially
impossible to forge correctly without physical access to the camera.

**Canon examples from the 6D output:**

```
Canon:ShutterCount     # total actuations on this specific body
Canon:LensID           # numerical ID matched against Canon's lens database
Canon:SerialNumber     # matches IFD0 serial — cross-validation
Canon:FirmwareVersion  # must be consistent with model release date
```

`ShutterCount` is the shutter actuation counter stored in the camera's internal
memory. A Canon 6D Mark II at shutter count 500 is either barely used or the
counter was reset (rare). At count 50000 it's a working body. More importantly,
the count should increment — if you have two images supposedly from the same body
taken minutes apart, the shutter count should differ by exactly the number of frames.

Forensic tests:
- Maker Notes block absent for a model that always produces them → suspicious
- `LensID` inconsistent with `LensModel` → fields edited independently
- `SerialNumber` in ExifIFD ≠ `SerialNumber` in XMP-aux → inconsistency
- Firmware version predates camera release date → impossible

### Composite Fields (ExifTool computed)

ExifTool computes derived values from the raw EXIF fields. These are cross-validations
that we get for free:

```
Composite:ScaleFactor35efl   # crop factor computed from FocalLength + FocalLength35efl
Composite:LightValue         # EV computed from ExposureTime + FNumber + ISO
Composite:DOF                # depth of field
Composite:LensID             # resolved lens name from LensInfo numeric data
Composite:FocalLength35efl   # "105.0 mm (35 mm equivalent: 159.5 mm)"
```

`ScaleFactor35efl` is the crop factor computed directly from the two focal length
fields. For the Canon 6D (full-frame), it returned `1.5` — which is WRONG for a
full-frame camera (should be 1.0). This is because the 105mm lens on full-frame
with FocalLengthIn35mm derived from the `XMP-aux:ApproximateFocusDistance` creates
a non-trivial equivalence. This demonstrates that even the Composite fields need
interpretation in context.

The `LightValue` is the most robust: it's computed purely from ExposureTime,
FNumber, and ISO. If it's outside the range of physically possible scenes
(-6 to +18 LV), the input fields are inconsistent.

### XMP-crs (Camera Raw Settings)

Lightroom and ACR embed the full edit history as XMP-crs fields. The Canon output
showed 80+ fields including every slider adjustment. While this doesn't directly
detect AI generation, it provides:

- **Proof of editing** — the presence of XMP-crs with non-zero adjustments
  confirms the image was processed in Lightroom/ACR, which requires an input file
  (camera RAW or JPEG). AI generators don't produce XMP-crs.
- **`RawFileName`** — the original RAW file name before JPEG export. A value like
  `_MG_6917.JPG` means this JPEG was exported from that specific file.
- **`ProcessVersion`** — the Lightroom/ACR process version. Must be consistent
  with the `HistorySoftwareAgent` version.

### ICC Profile cross-validation

The ICC profile embedded in the JPEG identifies the color space. Cameras embed
device-specific profiles. The Canon 6D embeds sRGB (IEC 61966-2.1).

Forensic tests:
- `ICC-header:ProfileCreator` should be consistent with `IFD0:Make` in the chain
  (Canon → Canon's sRGB profile, Nikon → Nikon's profile, etc.)
- `ProfileDateTime` in ICC header should be older than `DateTimeOriginal`
  (the color profile was created before the photo was taken)
- Mismatched profiles (e.g., ProPhoto RGB profile on a camera that doesn't use it)
  indicate post-processing pipeline changes

### IPTC and editorial metadata

```
IPTC:DateCreated       # editorial date — should match ExifIFD:DateTimeOriginal
IPTC:By-line           # photographer credit
IPTC:DigitalCreationDate
```

AI-generated images typically have no IPTC data. The presence of consistent
IPTC + EXIF with matching dates and photographer credit is mild positive evidence
of authenticity (easy to fake, but most AI users don't bother).

### Adobe APP14 marker

```
Adobe:DCTEncodeVersion  # JPEG encoder version
Adobe:ColorTransform    # YCbCr or CMYK
```

The `APP14` block is written by Adobe software during JPEG encoding. Its presence
means the JPEG was saved through an Adobe pipeline (Lightroom, Photoshop, Bridge).
Inconsistency: `APP14` present but `Software` field says something non-Adobe.

### PNG-specific: tEXt chunks

For PNG images, ExifTool reads text chunks that are invisible to Pillow.
AI generators frequently write their prompts or model info into tEXt chunks:

```
PNG:Parameters   # Stable Diffusion writes the full prompt here
PNG:Comment
PNG:Description
PNG:Software     # 'Stable Diffusion' or generator name
```

The Nano Banana 2 PNG — run it through ExifTool and check `PNG:Parameters`.
SD-generated PNGs almost always have the prompt, model name, sampler, and seed
embedded here. This is the most conclusive single field for SD detection.

---

## Revised three layers with ExifTool data

### Layer 1 — Presence and completeness (expanded)

Beyond the basic EXIF fields, ExifTool enables checking:

- XMP block present/absent
- Maker Notes block present/absent (and consistent with Make)
- IPTC block present/absent
- PNG tEXt chunks (for PNG images)
- Adobe APP14 marker consistent with Software field
- `PreservedFileName` format consistent with Make/Model naming convention

Camera naming conventions by manufacturer:
```
Canon:    IMG_XXXX.JPG  or  _MG_XXXX.JPG  (full-frame)
Nikon:    DSC_XXXX.NEF / XXXX.NEF
Sony:     DSCEXXXX.JPG / ARXXX.ARW
Fujifilm: DSCFXXXX.JPG / DSCRXXXX.RAF
iPhone:   IMG_XXXX.HEIC / XXXX.JPG (no maker pattern)
```

### Layer 2 — Physical consistency (expanded)

New tests enabled by ExifTool:

- `Composite:LightValue` out of physical range [-6, 18]
- `Canon:ShutterCount` = 0 or missing for a Canon that always writes it
- `ExifIFD:SerialNumber` ≠ `XMP-aux:SerialNumber` (same field, two places)
- `ExifIFD:LensModel` range incompatible with `ExifIFD:FocalLength`
  (e.g., 70-200mm lens with FocalLength = 24mm)
- `XMP-aux:Firmware` version released after `DateTimeOriginal`
- `Composite:ScaleFactor35efl` inconsistent with Make/Model sensor size

### Layer 3 — Software chain (expanded)

New tests enabled by ExifTool:

- `PNG:Parameters` contains AI generator string → score ≈ 1.0 immediately
- `PNG:Software` contains generator string
- `XMP-xmpMM:HistorySoftwareAgent` contains generator string
- `XMP-crs:RawFileName` absent when `Software` claims Lightroom processed it
  (Lightroom always writes RawFileName on export)
- `XMP-xmpMM:PreservedFileName` does not match any known camera naming pattern
- `HistoryAction` chain inconsistent (e.g., 'saved' without preceding 'derived')
- `Adobe:DCTEncodeVersion` present but `Software` is not Adobe

---

## Score architecture (revised)

Same additive-with-saturation principle, updated weights:

| Inconsistency | Weight | Source |
|---|---|---|
| PNG:Parameters with AI generator string | 0.95 | ExifTool only |
| Software/XMP field with AI generator string | 0.90 | ExifTool + Pillow |
| DateTimeOriginal > DateTime (impossible) | 0.40 | Both |
| SerialNumber mismatch (ExifIFD vs XMP-aux) | 0.35 | ExifTool only |
| Exposure equation violation (LightValue) | 0.35 | ExifTool (Composite) |
| Firmware version anachronism | 0.30 | ExifTool only |
| Lens range / FocalLength mismatch | 0.30 | ExifTool only |
| Software anachronism vs DateTime | 0.30 | Both |
| PreservedFileName format mismatch | 0.20 | ExifTool only |
| Maker Notes absent for known model | 0.20 | ExifTool only |
| XMP-crs absent with Lightroom Software | 0.15 | ExifTool only |
| Selective field absence | 0.20 | Both |
| No camera fields at all | 0.15 | Both |
| Suspicious completeness | 0.08 | Both |

---

## Implementation notes

### Subprocess call

```python
def get_metadata(image_path: str) -> Optional[dict]:
    """
    Calls ExifTool and returns a flat 'Group:Tag' dict.
    Returns None if ExifTool is not installed or the file is unreadable.
    """
    try:
        result = subprocess.run(
            ['exiftool', '-j', '-a', '-u', '-g1', image_path],
            capture_output=True, text=True, check=True, timeout=30,
        )
        grouped = json.loads(result.stdout)[0]
        return _flatten_grouped(grouped)
    except FileNotFoundError:
        # ExifTool not installed
        return None
    except subprocess.TimeoutExpired:
        return None
    except Exception:
        return None


def _flatten_grouped(grouped: dict) -> dict:
    """Flattens ExifTool -g1 nested dict into 'Group:Tag' pairs."""
    flat = {}
    for group, fields in grouped.items():
        if isinstance(fields, dict):
            for tag, value in fields.items():
                flat[f"{group}:{tag}"] = value
        else:
            flat[group] = fields
    return flat
```

### Checking ExifTool availability

```python
import shutil

def exiftool_available() -> bool:
    return shutil.which('exiftool') is not None
```

In `analyze_exif()`: if `not exiftool_available()`, return `enabled: False` with
a warning rather than crashing. This preserves the module contract for the Ensemble.

### pyproject.toml note

ExifTool is a system dependency, not a pip package.
Document it as a prerequisite in README, not in `dependencies`.

```
# macOS
brew install exiftool

# Linux / Docker
apt-get install -y libimage-exiftool-perl
```

The Docker check (`is_running_in_docker()`) should be uncommented when the
Dockerfile is written. Until then: assume installed, fail gracefully if absent.

### PNG-specific: tEXt chunk extraction

Stable Diffusion writes the full generation parameters into the PNG `parameters`
tEXt chunk. ExifTool surfaces this as `PNG:Parameters`. This field alone is
sufficient to identify SD-generated images with near-certainty when present.

```python
# In Layer 3 analysis:
png_params = flat.get('PNG:Parameters', '')
if png_params:
    # Check for SD parameter patterns: "Steps:", "Sampler:", "CFG scale:", "Seed:"
    sd_indicators = ['Steps:', 'Sampler:', 'CFG scale:', 'Seed:', 'Model hash:']
    if any(ind in png_params for ind in sd_indicators):
        # Conclusive SD detection
        penalty += 0.95
```

---

## What to expect from the three test images

**Canon 6D JPEG** — rich EXIF with XMP history, Lightroom edit chain, Canon Maker
Notes, lens serial. Should score very low. The `LensSerialNumber: 0000000000` is
a known quirk of some Canon lenses that don't report serial numbers — not suspicious.

**Nano Banana 2 PNG** — run ExifTool on it. If it's Stable Diffusion: `PNG:Parameters`
will contain the prompt. If it's Midjourney: check `PNG:Description` or `XMP:Description`.
Expect very low EXIF presence (no camera fields) and possibly a generator string.

**iPhone 14 Pro Max PNG** — rich EXIF with Apple Maker Notes (`Apple:RunTime`,
`Apple:MediaGroupUUID`), GPS, and Apple-specific fields. No XMP-crs (iPhones
don't use Lightroom). Should score low but via a different field set than the Canon.