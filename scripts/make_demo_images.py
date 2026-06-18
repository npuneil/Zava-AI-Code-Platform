"""Generate stylised sample images for the vision demo tabs.

These are deliberately schematic (not photo-real) — labelled, high-contrast
mock 'evidence' images that read clearly from the back of a room and that
the vision model can describe in plain language. Real customer demos
should swap these for the operator's own imagery.
"""
from __future__ import annotations
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math
import random

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "static" / "demo_images"

W, H = 1024, 768


def _font(size: int) -> ImageFont.ImageFont:
    # Try a few common Windows fonts; fall back to default if missing
    for name in ("segoeui.ttf", "arial.ttf", "consola.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _base(bg=(20, 24, 32)) -> Image.Image:
    return Image.new("RGB", (W, H), bg)


def _label_strip(draw: ImageDraw.ImageDraw, text: str, *, color=(255, 255, 255)) -> None:
    draw.rectangle([(0, H - 60), (W, H)], fill=(0, 0, 0))
    draw.text((20, H - 50), text, fill=color, font=_font(22))


# ────────────────────────────── HEALTHCARE ──────────────────────────────


def chest_xray() -> Image.Image:
    img = _base((8, 8, 8))
    d = ImageDraw.Draw(img)
    cx, cy = W // 2, H // 2 + 30
    # ribcage silhouette
    d.ellipse([(cx - 300, cy - 280), (cx + 300, cy + 240)], outline=(110, 110, 120), width=3)
    # spine
    for y in range(cy - 280, cy + 240, 22):
        d.rectangle([(cx - 16, y), (cx + 16, y + 14)], fill=(180, 180, 190), outline=(60, 60, 70))
    # ribs (curved arcs)
    for i, y in enumerate(range(cy - 220, cy + 200, 38)):
        offset = int(20 * math.sin(i * 0.6))
        d.arc([(cx - 280, y - 30 + offset), (cx, y + 30 + offset)], 200, 340, fill=(160, 160, 170), width=3)
        d.arc([(cx, y - 30 + offset), (cx + 280, y + 30 + offset)], 200, 340, fill=(160, 160, 170), width=3)
    # heart shadow
    d.ellipse([(cx - 100, cy - 30), (cx + 60, cy + 160)], outline=(220, 80, 80), width=3)
    d.text((cx + 70, cy + 60), "Heart silhouette\n(slightly enlarged)", fill=(220, 120, 120), font=_font(16))
    # right lower lobe opacity
    d.ellipse([(cx + 100, cy + 80), (cx + 240, cy + 200)], fill=(220, 220, 230), outline=(255, 90, 90), width=4)
    d.text((cx + 100, cy + 210), "RLL opacity — query infiltrate", fill=(255, 130, 130), font=_font(18))
    # markers
    d.text((40, 40), "L", fill=(255, 255, 255), font=_font(48))
    d.text((W - 80, 40), "R", fill=(255, 255, 255), font=_font(48))
    _label_strip(d, "CXR · AP upright · Pt MRN ***  ·  HOUSTON AI TOUR demo image (synthetic)")
    return img


def derm_lesion() -> Image.Image:
    img = _base((232, 200, 178))
    d = ImageDraw.Draw(img)
    # skin texture
    rng = random.Random(7)
    for _ in range(4000):
        x = rng.randint(0, W); y = rng.randint(0, H - 60)
        c = 210 + rng.randint(-25, 25)
        d.point((x, y), fill=(c, c - 20, c - 40))
    cx, cy = W // 2, H // 2 - 20
    # asymmetric pigmented lesion with irregular border (ABCDE)
    rng2 = random.Random(11)
    pts = []
    for theta in range(0, 360, 6):
        r = 160 + rng2.randint(-50, 60)
        x = cx + int(r * math.cos(math.radians(theta)))
        y = cy + int(r * 0.85 * math.sin(math.radians(theta)))
        pts.append((x, y))
    d.polygon(pts, fill=(70, 40, 30), outline=(20, 10, 5))
    # variegated colour patches inside the lesion
    for _ in range(60):
        rx = cx + rng2.randint(-110, 110); ry = cy + rng2.randint(-80, 80)
        rr = rng2.randint(8, 22)
        col = rng2.choice([(40, 20, 10), (100, 60, 30), (10, 5, 5), (130, 90, 60)])
        d.ellipse([(rx - rr, ry - rr), (rx + rr, ry + rr)], fill=col)
    # ruler
    d.rectangle([(W - 200, H - 130), (W - 40, H - 100)], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
    for i in range(11):
        x = W - 200 + i * 16
        d.line([(x, H - 130), (x, H - 100)], fill=(0, 0, 0), width=2)
        d.text((x - 4, H - 95), f"{i}", fill=(0, 0, 0), font=_font(12))
    d.text((W - 200, H - 145), "scale: cm", fill=(0, 0, 0), font=_font(14))
    _label_strip(d, "Dermatology · L scapula  ·  6.4 mm pigmented lesion, irregular borders, multi-tone")
    return img


def hand_xray() -> Image.Image:
    img = _base((6, 6, 6))
    d = ImageDraw.Draw(img)
    # palm + fingers stylised as connected rectangles
    cx, cy = W // 2, H // 2 + 80
    d.rounded_rectangle([(cx - 140, cy - 20), (cx + 140, cy + 180)], radius=24, outline=(220, 220, 230), width=3, fill=(70, 70, 80))
    # 5 fingers as stacked phalanges
    finger_origins = [(cx - 120, cy - 20), (cx - 70, cy - 40), (cx - 20, cy - 50), (cx + 30, cy - 40), (cx + 90, cy + 20)]
    for i, (fx, fy) in enumerate(finger_origins):
        joints = 4 if i == 4 else 4
        h = 60
        for j in range(joints):
            top = fy - (joints - j) * h
            d.rounded_rectangle([(fx, top), (fx + 32, top + h - 6)], radius=10, outline=(220, 220, 230), width=2, fill=(80, 80, 90))
    # highlight fracture on 5th metacarpal
    fx, fy = finger_origins[4]
    d.line([(fx + 16, fy + 110), (fx + 24, fy + 130)], fill=(255, 80, 80), width=4)
    d.text((fx + 40, fy + 100), "5th metacarpal\nspiral fracture", fill=(255, 120, 120), font=_font(18))
    # marker
    d.text((40, 40), "R", fill=(255, 255, 255), font=_font(48))
    _label_strip(d, "Hand XR · PA + oblique  ·  5th metacarpal neck fracture, angulated  ·  synthetic demo image")
    return img


# ────────────────────────────── ENERGY ──────────────────────────────


def pressure_gauge() -> Image.Image:
    img = _base((40, 44, 50))
    d = ImageDraw.Draw(img)
    cx, cy = W // 2, H // 2
    # gauge face
    d.ellipse([(cx - 280, cy - 280), (cx + 280, cy + 280)], fill=(240, 235, 220), outline=(120, 100, 60), width=8)
    d.ellipse([(cx - 240, cy - 240), (cx + 240, cy + 240)], outline=(60, 60, 60), width=2)
    # tick marks
    for i in range(0, 11):
        ang = math.radians(225 - i * 27)
        x1 = cx + int(220 * math.cos(ang)); y1 = cy - int(220 * math.sin(ang))
        x2 = cx + int(240 * math.cos(ang)); y2 = cy - int(220 * math.sin(ang)) - 0
        x2b = cx + int(240 * math.cos(ang)); y2b = cy - int(240 * math.sin(ang))
        d.line([(x1, y1), (x2b, y2b)], fill=(20, 20, 20), width=4)
        # labels 0..1000 psi
        lx = cx + int(190 * math.cos(ang)); ly = cy - int(190 * math.sin(ang))
        d.text((lx - 14, ly - 12), f"{i * 100}", fill=(20, 20, 20), font=_font(20))
    # red zone above 800
    for i in range(80, 100):
        ang1 = math.radians(225 - i * 2.7)
        ang2 = math.radians(225 - (i + 1) * 2.7)
        for r in range(230, 240):
            x1 = cx + int(r * math.cos(ang1)); y1 = cy - int(r * math.sin(ang1))
            d.point((x1, y1), fill=(200, 30, 30))
    # needle pointed at ~880 (red zone)
    ang = math.radians(225 - 8.8 * 27)
    nx = cx + int(200 * math.cos(ang)); ny = cy - int(200 * math.sin(ang))
    d.line([(cx, cy), (nx, ny)], fill=(180, 20, 20), width=8)
    d.ellipse([(cx - 20, cy - 20), (cx + 20, cy + 20)], fill=(40, 40, 40))
    d.text((cx - 60, cy + 90), "PSI", fill=(20, 20, 20), font=_font(28))
    d.text((cx - 200, cy - 100), "WELL HEAD", fill=(20, 20, 20), font=_font(24))
    # rust + scratches on housing
    rng = random.Random(3)
    for _ in range(80):
        x = rng.randint(0, W); y = rng.randint(0, H - 60)
        d.ellipse([(x, y), (x + rng.randint(3, 10), y + rng.randint(3, 10))], fill=(140, 70, 30))
    _label_strip(d, "Wellhead pressure gauge  ·  reads ~880 psi in red zone  ·  visible housing rust")
    return img


def storage_tank_weld() -> Image.Image:
    img = _base((90, 95, 100))
    d = ImageDraw.Draw(img)
    # tank wall (curved gradient)
    for y in range(0, H - 60):
        c = 110 + int(40 * math.sin(y * 0.005))
        d.line([(0, y), (W, y)], fill=(c, c + 5, c + 10))
    # horizontal weld seam
    seam_y = H // 2
    d.rectangle([(0, seam_y - 14), (W, seam_y + 14)], fill=(70, 70, 75))
    for x in range(0, W, 12):
        d.ellipse([(x, seam_y - 12), (x + 14, seam_y + 12)], outline=(40, 40, 45), width=2, fill=(120, 120, 125))
    # corrosion patch
    rng = random.Random(5)
    for _ in range(2000):
        x = rng.randint(W // 2 - 180, W // 2 + 180)
        y = rng.randint(seam_y - 60, seam_y + 80)
        if (x - W // 2) ** 2 / 180 ** 2 + (y - seam_y - 10) ** 2 / 70 ** 2 < 1:
            c = rng.choice([(140, 70, 30), (110, 50, 20), (90, 40, 15)])
            d.point((x, y), fill=c)
    d.ellipse([(W // 2 - 180, seam_y - 50), (W // 2 + 180, seam_y + 80)], outline=(220, 60, 60), width=4)
    d.text((W // 2 - 180, seam_y + 90), "External corrosion at weld seam — visible pitting", fill=(255, 120, 120), font=_font(20))
    # rivet/inspection marker
    d.text((40, 40), "TANK T-204 · INSP 2026-05-27", fill=(240, 240, 240), font=_font(20))
    _label_strip(d, "API 653 inspection  ·  external corrosion + pitting along horizontal weld seam")
    return img


def compressor_skid() -> Image.Image:
    img = _base((30, 32, 36))
    d = ImageDraw.Draw(img)
    # skid base
    d.rectangle([(40, H - 200), (W - 40, H - 120)], fill=(60, 60, 70), outline=(120, 120, 130), width=3)
    # compressor cylinders
    for i, x in enumerate([180, 380, 580, 780]):
        d.rounded_rectangle([(x - 60, H - 380), (x + 60, H - 200)], radius=20, fill=(150, 130, 80), outline=(60, 60, 60), width=3)
        d.ellipse([(x - 40, H - 360), (x + 40, H - 280)], outline=(40, 40, 40), width=2)
        d.text((x - 28, H - 330), f"S{i + 1}", fill=(20, 20, 20), font=_font(28))
    # piping above
    d.line([(60, 200), (W - 60, 200)], fill=(180, 60, 60), width=14)
    for x in [180, 380, 580, 780]:
        d.line([(x, 200), (x, H - 380)], fill=(180, 60, 60), width=10)
    # oil leak under stage 2
    leak_pts = [(360, H - 200), (370, H - 180), (380, H - 160), (395, H - 140), (410, H - 130), (390, H - 120), (370, H - 130), (355, H - 145), (340, H - 165), (350, H - 185)]
    d.polygon(leak_pts, fill=(40, 25, 10))
    d.text((430, H - 170), "Oil pool under Stage 2 cylinder", fill=(255, 180, 80), font=_font(18))
    # vibration indicator
    d.ellipse([(380 - 12, H - 380 - 12), (380 + 12, H - 380 + 12)], fill=(220, 60, 60))
    d.text((400, H - 392), "VIB ALARM 0.42 in/s", fill=(255, 120, 120), font=_font(18))
    # tag
    d.text((40, 40), "CMP-02  ·  ARIEL JGK-4  ·  STN-14", fill=(240, 240, 240), font=_font(22))
    _label_strip(d, "Compressor skid · stage-2 oil pooling + vibration alarm  ·  recommend inspection on next walkaround")
    return img


# ────────────────────────────── CONSTRUCTION ──────────────────────────────


def missing_ppe() -> Image.Image:
    img = _base((140, 150, 160))
    d = ImageDraw.Draw(img)
    # ground
    d.rectangle([(0, H - 200), (W, H - 60)], fill=(80, 75, 70))
    # scaffold frame
    for x in [80, 280, 480, 680, 880]:
        d.rectangle([(x, 200), (x + 12, H - 200)], fill=(180, 150, 60), outline=(80, 60, 20), width=2)
    for y in [240, 360, 480, 600]:
        d.rectangle([(80, y), (892, y + 8)], fill=(180, 150, 60), outline=(80, 60, 20), width=1)
    # two workers — one with hard hat, one without
    # worker A: hard hat, vest
    d.ellipse([(220, 360), (270, 410)], fill=(240, 200, 160))  # head
    d.arc([(210, 340), (280, 380)], 180, 360, fill=(255, 215, 0), width=14)  # yellow hardhat
    d.rectangle([(215, 410), (275, 510)], fill=(255, 140, 30))  # hi-vis vest
    d.rectangle([(215, 510), (275, 600)], fill=(50, 50, 80))  # pants
    # worker B: NO hard hat, no vest
    d.ellipse([(560, 360), (610, 410)], fill=(240, 200, 160))  # head bare
    # short hair
    d.arc([(555, 350), (615, 395)], 180, 360, fill=(60, 40, 20), width=8)
    d.rectangle([(555, 410), (615, 510)], fill=(80, 100, 140))  # t-shirt only
    d.rectangle([(555, 510), (615, 600)], fill=(50, 50, 80))
    # flags
    d.rectangle([(540, 320), (640, 350)], outline=(255, 80, 80), width=4)
    d.text((640, 320), "NO hard hat", fill=(255, 100, 100), font=_font(20))
    d.rectangle([(540, 410), (640, 510)], outline=(255, 80, 80), width=4)
    d.text((640, 450), "NO hi-vis vest", fill=(255, 100, 100), font=_font(20))
    # OK label for worker A
    d.rectangle([(200, 320), (300, 350)], outline=(120, 240, 120), width=4)
    d.text((105, 320), "PPE OK", fill=(120, 240, 120), font=_font(20))
    # site sign
    d.rectangle([(40, 40), (340, 100)], fill=(255, 230, 60), outline=(0, 0, 0), width=3)
    d.text((54, 56), "ALL PPE REQUIRED", fill=(0, 0, 0), font=_font(24))
    _label_strip(d, "Scaffold WP-2  ·  worker on right missing hard hat + hi-vis  ·  HOTSHOT review required")
    return img


def trip_hazard() -> Image.Image:
    img = _base((180, 180, 180))
    d = ImageDraw.Draw(img)
    # concrete floor
    rng = random.Random(13)
    for _ in range(6000):
        x = rng.randint(0, W); y = rng.randint(0, H - 60)
        c = 170 + rng.randint(-25, 25)
        d.point((x, y), fill=(c, c, c - 8))
    # extension cord snaking across the floor
    pts = [(60, 200), (180, 280), (320, 220), (480, 320), (640, 260), (820, 360), (W - 40, 320)]
    for i in range(len(pts) - 1):
        d.line([pts[i], pts[i + 1]], fill=(255, 180, 30), width=18)
        d.line([pts[i], pts[i + 1]], fill=(80, 60, 0), width=4)
    # tool bag
    d.rounded_rectangle([(420, 460), (560, 540)], radius=12, fill=(120, 80, 40), outline=(50, 30, 10), width=3)
    d.text((430, 480), "TOOL BAG", fill=(0, 0, 0), font=_font(16))
    # corridor egress arrow
    d.polygon([(W - 200, 80), (W - 60, 80), (W - 60, 60), (W - 30, 100), (W - 60, 140), (W - 60, 120), (W - 200, 120)], fill=(80, 200, 80))
    d.text((W - 190, 88), "EGRESS", fill=(0, 0, 0), font=_font(20))
    # callout
    d.rectangle([(160, 240), (700, 580)], outline=(255, 80, 80), width=4)
    d.text((170, 588), "Energised extension cord crossing primary egress route", fill=(255, 100, 100), font=_font(18))
    _label_strip(d, "Floor 3 corridor  ·  trip hazard + egress obstruction  ·  immediate housekeeping action")
    return img


def scaffold_inspection() -> Image.Image:
    img = _base((110, 130, 160))
    d = ImageDraw.Draw(img)
    # sky gradient
    for y in range(0, H - 60):
        c = 110 + int((y / H) * 50)
        d.line([(0, y), (W, y)], fill=(c, c + 10, c + 30))
    # building edge
    d.rectangle([(W - 240, 0), (W, H - 60)], fill=(140, 130, 110), outline=(60, 50, 40), width=2)
    for fy in range(80, H - 60, 120):
        for fx in range(W - 220, W - 20, 80):
            d.rectangle([(fx, fy), (fx + 50, fy + 70)], fill=(80, 100, 130), outline=(40, 50, 70), width=2)
    # scaffold (multi-level)
    for level in range(4):
        y = 200 + level * 130
        d.rectangle([(60, y), (W - 240, y + 10)], fill=(200, 170, 60), outline=(80, 60, 20), width=2)
        d.rectangle([(60, y - 70), (W - 240, y - 60)], fill=(220, 30, 30), outline=(80, 0, 0), width=2)  # red guardrail
        # planks
        for x in range(60, W - 240, 60):
            d.rectangle([(x, y + 10), (x + 56, y + 20)], fill=(160, 120, 70), outline=(60, 40, 20), width=1)
    # vertical posts
    for x in [60, 260, 460, 660]:
        d.rectangle([(x, 200), (x + 12, H - 200)], fill=(200, 170, 60), outline=(80, 60, 20), width=2)
    # missing guardrail panel — level 2
    flag_y = 200 + 1 * 130
    d.line([(260, flag_y - 70), (460, flag_y - 60)], fill=(20, 24, 32), width=10)
    d.rectangle([(260, flag_y - 90), (460, flag_y + 30)], outline=(255, 80, 80), width=4)
    d.text((260, flag_y + 36), "Missing mid-rail (Level 2)", fill=(255, 120, 120), font=_font(18))
    # green-tag area
    d.rectangle([(60, 200), (250, 290)], outline=(120, 240, 120), width=3)
    d.text((68, 208), "Green-tagged section", fill=(160, 240, 160), font=_font(16))
    # tag
    d.text((40, 40), "Scaffold S-12  ·  Level 2 — visual safety walk", fill=(240, 240, 240), font=_font(22))
    _label_strip(d, "Scaffold inspection · OSHA 1926.451 — mid-rail missing between posts  ·  red-tag pending")
    return img


# ────────────────────────────── DRIVER ──────────────────────────────


JOBS = {
    "healthcare": {
        "chest_xray.png": chest_xray,
        "derm_lesion.png": derm_lesion,
        "hand_xray.png": hand_xray,
    },
    "energy": {
        "pressure_gauge.png": pressure_gauge,
        "storage_tank_weld.png": storage_tank_weld,
        "compressor_skid.png": compressor_skid,
    },
    "construction": {
        "missing_ppe.png": missing_ppe,
        "trip_hazard.png": trip_hazard,
        "scaffold_inspection.png": scaffold_inspection,
    },
}


def main() -> None:
    for industry, jobs in JOBS.items():
        out_dir = OUT / industry
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname, fn in jobs.items():
            path = out_dir / fname
            img = fn()
            img.save(path, "PNG", optimize=True)
            print(f"  wrote {path.relative_to(ROOT)}  ({path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
