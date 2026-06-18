"""Generate two realistic-looking punch-list photos for the RFI tab.

We synthesize annotated job-site photos with PIL — no external assets needed.
They are intentionally illustrative (not photoreal) so the screen reads from
the back of the room: gray door + jamb + measurement tape + callouts.
"""
from __future__ import annotations
import os, random, math
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = os.path.join(os.path.dirname(__file__), "..", "static", "demo_images", "construction")
os.makedirs(OUT, exist_ok=True)

def _font(size: int) -> ImageFont.FreeTypeFont:
    for name in ("seguiemj.ttf", "segoeui.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    return ImageFont.load_default()

def _noise(img: Image.Image, amount: int = 8) -> Image.Image:
    px = img.load()
    rnd = random.Random(7)
    for y in range(0, img.height, 2):
        for x in range(0, img.width, 2):
            r, g, b = px[x, y][:3]
            d = rnd.randint(-amount, amount)
            px[x, y] = (max(0, min(255, r + d)), max(0, min(255, g + d)), max(0, min(255, b + d)))
    return img

def _label(d: ImageDraw.ImageDraw, x: int, y: int, text: str, *, bg=(255, 213, 0), fg=(20, 20, 20), pad=10):
    f = _font(28)
    bbox = d.textbbox((0, 0), text, font=f)
    w = bbox[2] - bbox[0] + pad * 2
    h = bbox[3] - bbox[1] + pad * 2
    d.rectangle([x, y, x + w, y + h], fill=bg, outline=(0, 0, 0), width=3)
    d.text((x + pad - bbox[0], y + pad - bbox[1]), text, font=f, fill=fg)
    return w, h

def _arrow(d: ImageDraw.ImageDraw, p1, p2, color=(255, 213, 0), width=6):
    d.line([p1, p2], fill=color, width=width)
    ang = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    L = 18
    for s in (0.4, -0.4):
        a = ang + math.pi + s
        d.line([p2, (p2[0] + L * math.cos(a), p2[1] + L * math.sin(a))], fill=color, width=width)

def door_gap():
    W, H = 960, 640
    img = Image.new("RGB", (W, H), (185, 178, 168))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 60], fill=(160, 152, 142))
    d.rectangle([0, H - 90, W, H], fill=(80, 70, 60))
    jamb_x = 250
    door_w = 360
    d.rectangle([jamb_x - 18, 60, jamb_x, H - 90], fill=(70, 50, 35))
    d.rectangle([jamb_x + door_w, 60, jamb_x + door_w + 18, H - 90], fill=(70, 50, 35))
    d.rectangle([jamb_x - 18, 60, jamb_x + door_w + 18, 90], fill=(70, 50, 35))
    d.rectangle([jamb_x, 92, jamb_x + door_w, H - 90], fill=(140, 100, 70))
    d.rectangle([jamb_x + 30, 130, jamb_x + 170, 320], outline=(60, 40, 25), width=4)
    d.rectangle([jamb_x + 190, 130, jamb_x + door_w - 30, 320], outline=(60, 40, 25), width=4)
    d.rectangle([jamb_x + 30, 360, jamb_x + 170, 520], outline=(60, 40, 25), width=4)
    d.rectangle([jamb_x + 190, 360, jamb_x + door_w - 30, 520], outline=(60, 40, 25), width=4)
    d.ellipse([jamb_x + door_w - 60, 330, jamb_x + door_w - 36, 354], fill=(200, 180, 120), outline=(80, 70, 30), width=2)
    d.rectangle([jamb_x, 90, jamb_x + door_w, 110], fill=(20, 20, 25))
    tape_x = jamb_x + 130
    d.rectangle([tape_x - 16, 80, tape_x + 16, 240], fill=(255, 213, 0), outline=(0, 0, 0), width=2)
    for i, lab in enumerate(["1/2", "1", "1 1/2", "2"]):
        y = 110 + i * 32
        d.line([tape_x - 16, y, tape_x + 16, y], fill=(0, 0, 0), width=2)
        d.text((tape_x + 22, y - 10), lab + '"', font=_font(16), fill=(20, 20, 20))
    _label(d, 600, 60, "Door 304B")
    _arrow(d, (700, 110), (jamb_x + door_w / 2, 100))
    _label(d, 600, 200, '5/8" gap @ head  (spec 1/4")', bg=(220, 30, 30), fg=(255, 255, 255))
    _arrow(d, (700, 250), (jamb_x + door_w - 60, 100))
    d.text((20, H - 38), "RFI-214  -  Door 304B  -  walk 11/06  -  N. Misak (PM)", font=_font(18), fill=(255, 255, 255))
    img = _noise(img, 6)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.4))
    return img

def carpet_gap():
    W, H = 960, 640
    img = Image.new("RGB", (W, H), (95, 78, 62))
    d = ImageDraw.Draw(img)
    for y in range(360, H):
        for x in range(0, W, 4):
            shade = 60 + ((x * 7 + y * 13) % 25)
            d.line([x, y, x + 3, y], fill=(shade, shade - 10, shade - 25))
    d.rectangle([0, 0, W, 340], fill=(140, 100, 70))
    d.rectangle([0, 340, W, 370], fill=(20, 18, 16))
    d.line([0, 340, W, 340], fill=(40, 30, 20), width=3)
    scale_x = W - 150
    d.rectangle([scale_x, 200, scale_x + 70, 470], fill=(255, 240, 200), outline=(0, 0, 0), width=3)
    for i in range(0, 14):
        y = 210 + i * 18
        w = 22 if i % 2 == 0 else 14
        d.line([scale_x + 4, y, scale_x + 4 + w, y], fill=(0, 0, 0), width=2)
        if i % 2 == 0:
            d.text((scale_x + 32, y - 9), str(i // 2) + '"', font=_font(14), fill=(0, 0, 0))
    _label(d, 60, 380, '1 1/8" clearance  (FF&E spec 3/8")', bg=(220, 30, 30), fg=(255, 255, 255))
    _arrow(d, (200, 440), (260, 355))
    _label(d, 60, 60, "Bottom - Door 304B")
    d.text((20, H - 32), "RFI-214  -  carpet clearance  -  sheet A-601 Note 4 noncompliant",
           font=_font(18), fill=(255, 255, 255))
    img = _noise(img, 5)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
    return img

def main():
    out1 = os.path.join(OUT, "rfi_door_gap.png")
    out2 = os.path.join(OUT, "rfi_carpet_gap.png")
    door_gap().save(out1, "PNG", optimize=True)
    carpet_gap().save(out2, "PNG", optimize=True)
    for p in (out1, out2):
        print(f"  wrote {p}  ({os.path.getsize(p)//1024} KB)")

if __name__ == "__main__":
    main()
