#!/usr/bin/env python3
"""Generate FireXAI app icon programmatically without PIL dependency."""
import struct, zlib, os

def make_chunk(chunk_type, data):
    c = chunk_type + data
    return struct.pack('>I', len(data)) + c + struct.pack('>I', zlib.crc32(c) & 0xFFFFFFFF)

def create_png(width, height, pixels_rgb):
    sig = bytes([137,80,78,71,13,10,26,10])
    ihdr = make_chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
    raw = b''
    for row in pixels_rgb:
        raw += b'\x00'
        for r,g,b in row:
            raw += bytes([r,g,b])
    idat = make_chunk(b'IDAT', zlib.compress(raw, 9))
    iend = make_chunk(b'IEND', b'')
    return sig + ihdr + idat + iend

size = 256
cx, cy = size // 2, size // 2

pixels = []
for y in range(size):
    row = []
    for x in range(size):
        dx = x - cx
        dy = y - cy
        dist = (dx**2 + dy**2) ** 0.5

        # Outside circle → transparent/black
        if dist > cx - 1:
            row.append((0, 0, 0))
            continue

        # Orange border ring
        if dist > cx - 18:
            t = (dist - (cx - 18)) / 18.0
            r = int(251 * (1-t) + 200 * t)
            g = int(146 * (1-t) + 80 * t)
            b = int(60 * (1-t) + 20 * t)
            row.append((r, g, b))
            continue

        # Dark background
        bg = (13, 10, 5)

        # Fire body
        # Normalize position within inner circle
        norm_y = 1.0 - (y / size)          # 0=top, 1=bottom (flame goes up)
        flame_center_x = cx
        flame_half_w = cx * 0.38 * (1.0 - norm_y * 0.5)
        in_flame = abs(dx) < flame_half_w and dy < cx * 0.42

        # Flame tip (narrower, brighter)
        tip_hw = cx * 0.12
        in_tip = abs(dx) < tip_hw and dy < cy * -0.05 and dy > -cx * 0.45

        if in_tip:
            t2 = (-dy - cy * 0.05) / (cx * 0.4)
            r = 255
            g = int(235 + t2 * 20)
            b = int(180 + t2 * 75)
            row.append((min(255,r), min(255,g), min(255,b)))
        elif in_flame:
            # Gradient: deep red at bottom → orange → yellow at top
            t = max(0.0, min(1.0, (cy * 0.42 - dy) / (cx * 0.84)))
            r = 255
            g = int(40 + t * 180)
            b = int(t * 30)
            row.append((r, min(255, g), min(255, b)))
        else:
            row.append(bg)
    pixels.append(row)

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'icon.png')
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, 'wb') as f:
    f.write(create_png(size, size, pixels))
print(f"Icon saved to {os.path.abspath(out_path)}")
