"""
紹介動画（約2分）を組み立てる。

1. カットごとに、テロップなしの動画（1920x1080）を作る
   - カット1・2: 作業映像（--work-video）を全画面で
   - カット3・9・10: 図・タイトル画面（この中で描く）
   - カット4〜8: record_screens.py の画面録画を、スマホの枠に入れて
2. つないで、テロップなしの完成版（promo_clean.mp4）を作る
3. telops.csv のテロップを合成して、promo_telops.mp4 を作る

テロップの文言・表示時間を直すときは telops.csv を書き換えて `--telops-only` で合成だけやり直す
（録画やカットの作り直しは不要）。

使い方:
    python promo/compose_promo.py --work-video 作業動画.mp4 --rec 録画フォルダ --out 出力フォルダ
    python promo/compose_promo.py --out 出力フォルダ --telops-only
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
TELOPS = HERE / "telops.csv"
W, H, FPS = 1920, 1080, 30
FONT_CANDIDATES = ["/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
                   "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf"]
FONT_NAME = "IPAGothic"
ACCENT = (230, 126, 0)

# 台本のカット（秒数の合計は1分54秒）
CUTS = [
    ("cut01", 8, "footage_wide"),
    ("cut02", 10, "footage_close"),
    ("cut03", 10, "diagram"),
    ("cut04", 14, "phone"),
    ("cut05", 12, "phone"),
    ("cut06", 18, "phone"),
    ("cut07", 14, "phone"),
    ("cut08", 20, "phone"),
    ("cut09", 8, "diagram"),
    # ("cut10", 6, "endcard"),  # 終わりのタイトル画面。使うときは、この行と telops.csv の最後の行を戻す
]
# 画面録画を台本の秒数に合わせるとき、どこまで速めてよいか（文字入力が速く見えすぎないように）
MAX_SPEEDUP = {"cut05": 3.0}  # 自動処理の待ち時間は早送りしてよい
DEFAULT_MAX_SPEEDUP = 1.2

# スマホの枠（画面録画は 390x844）
SCREEN_H = 860
SCREEN_W = round(SCREEN_H * 390 / 844)
BEZEL = 16
PHONE_W, PHONE_H = SCREEN_W + BEZEL * 2, SCREEN_H + BEZEL * 2
PHONE_X, PHONE_Y = (W - PHONE_W) // 2, 26


def font(size):
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    raise SystemExit("日本語フォントが見つかりません")


def run(args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


# --- 図・背景を描く ---
def background(path):
    img = Image.new("RGB", (W, H))
    draw = ImageDraw.Draw(img)
    for y in range(H):
        t = y / H
        draw.line([(0, y), (W, y)], fill=(int(245 - 14 * t), int(241 - 14 * t), int(235 - 16 * t)))
    draw.rectangle([0, 0, W, 10], fill=ACCENT)
    img.save(path)


def phone_bezel(path):
    """画面の部分だけ透明にしたスマホの枠。"""
    img = Image.new("RGBA", (PHONE_W, PHONE_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([0, 0, PHONE_W - 1, PHONE_H - 1], radius=58, fill=(20, 20, 22, 255))
    draw.rounded_rectangle([3, 3, PHONE_W - 4, PHONE_H - 4], radius=55, outline=(70, 70, 74, 255), width=2)
    mask = Image.new("L", (PHONE_W, PHONE_H), 0)
    ImageDraw.Draw(mask).rounded_rectangle([BEZEL, BEZEL, BEZEL + SCREEN_W - 1, BEZEL + SCREEN_H - 1], radius=44, fill=255)
    img.paste((0, 0, 0, 0), (0, 0), mask)
    shadow = Image.new("RGBA", (PHONE_W + 60, PHONE_H + 60), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle([30, 36, PHONE_W + 30, PHONE_H + 36], radius=60, fill=(0, 0, 0, 70))
    from PIL import ImageFilter
    shadow = shadow.filter(ImageFilter.GaussianBlur(14))
    full = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    full.alpha_composite(shadow, (PHONE_X - 30, PHONE_Y - 30))
    # 影の上に、画面部分を抜いた枠を重ねる（画面部分は録画が見えるように透明のまま）
    hole = Image.new("L", (W, H), 0)
    ImageDraw.Draw(hole).rounded_rectangle([PHONE_X + BEZEL, PHONE_Y + BEZEL, PHONE_X + BEZEL + SCREEN_W - 1,
                                            PHONE_Y + BEZEL + SCREEN_H - 1], radius=44, fill=255)
    full.paste((0, 0, 0, 0), (0, 0), hole)
    full.alpha_composite(img, (PHONE_X, PHONE_Y))
    full.save(path)


def draw_icon(draw, kind, cx, cy):
    if kind == "camera":  # スマホで撮影
        draw.rounded_rectangle([cx - 55, cy - 95, cx + 55, cy + 95], radius=18, fill=(45, 45, 48))
        draw.rounded_rectangle([cx - 45, cy - 80, cx + 45, cy + 70], radius=8, fill=(120, 170, 210))
        draw.ellipse([cx - 16, cy - 20, cx + 16, cy + 12], fill=(220, 40, 40))
    elif kind == "auto":  # 自動で整理（書類と字幕）
        draw.rounded_rectangle([cx - 70, cy - 90, cx + 70, cy + 90], radius=10, fill=(255, 255, 255), outline=(60, 60, 60), width=5)
        for i, w in enumerate([100, 80, 100, 60]):
            draw.rounded_rectangle([cx - 50, cy - 60 + i * 35, cx - 50 + w, cy - 46 + i * 35], radius=6, fill=ACCENT if i == 0 else (150, 150, 150))
    else:  # いつでも学べる（再生）
        draw.rounded_rectangle([cx - 90, cy - 65, cx + 90, cy + 65], radius=14, fill=(45, 45, 48))
        draw.polygon([(cx - 22, cy - 34), (cx - 22, cy + 34), (cx + 38, cy)], fill=(255, 255, 255))


def diagram(path):
    """撮影 → 自動で整理 → いつでも学べる の図（文字は図の一部。説明のテロップは別に合成）。"""
    background(path)
    img = Image.open(path)
    draw = ImageDraw.Draw(img)
    cards = [("camera", "① 撮影", "スマホで撮って投稿"), ("auto", "② 自動で整理", "字幕・手順書・タグ"),
             ("auto_play", "③ いつでも学べる", "検索・見たい場面から再生")]
    cw, ch, gap = 470, 520, 110
    x0 = (W - (cw * 3 + gap * 2)) // 2
    y0 = 170
    for i, (icon, label, sub) in enumerate(cards):
        x = x0 + i * (cw + gap)
        draw.rounded_rectangle([x + 6, y0 + 10, x + cw + 6, y0 + ch + 10], radius=28, fill=(0, 0, 0, 30))
        draw.rounded_rectangle([x, y0, x + cw, y0 + ch], radius=28, fill=(255, 255, 255), outline=ACCENT, width=6)
        draw_icon(draw, "camera" if icon == "camera" else ("auto" if icon == "auto" else "play"), x + cw // 2, y0 + 170)
        f1, f2 = font(54), font(34)
        draw.text((x + cw // 2, y0 + 340), label, font=f1, fill=(34, 34, 34), anchor="mm")
        draw.text((x + cw // 2, y0 + 420), sub, font=f2, fill=(90, 90, 90), anchor="mm")
        if i < 2:
            ax = x + cw + 22
            draw.polygon([(ax, y0 + ch // 2 - 34), (ax, y0 + ch // 2 + 34), (ax + 64, y0 + ch // 2)], fill=ACCENT)
    img.save(path)


def endcard(path):
    img = Image.new("RGB", (W, H), (38, 40, 43))
    draw = ImageDraw.Draw(img)
    draw.rectangle([W // 2 - 260, H // 2 + 90, W // 2 + 260, H // 2 + 98], fill=ACCENT)
    img.save(path)


# --- カットを作る ---
def still_clip(image, seconds, out, zoom=0.04):
    """静止画を、ゆっくり寄りながら見せる。"""
    frames = seconds * FPS
    run(["-loop", "1", "-framerate", str(FPS), "-i", str(image), "-t", str(seconds),
         "-vf", f"zoompan=z='1+{zoom}*on/{frames}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={FPS},format=yuv420p",
         "-c:v", "libx264", "-preset", "medium", "-crf", "18", str(out)])


def footage_clip(source, seconds, out, close=False):
    """作業映像を全画面で。元が短いので、ゆっくり再生してゆっくり寄る。"""
    duration = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                     str(source)], capture_output=True, text=True).stdout.strip())
    slow = max(seconds / duration, 1.0)
    crop = "crop=iw/1.5:ih/1.5:(iw-ow)/2:ih-oh," if close else ""
    frames = seconds * FPS
    vf = (f"setpts={slow}*PTS,fps={FPS},{crop}scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
          f"zoompan=z='1+0.06*on/{frames}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={FPS},"
          f"tpad=stop_mode=clone:stop_duration={seconds},format=yuv420p")
    run(["-i", str(source), "-an", "-t", str(seconds), "-vf", vf, "-c:v", "libx264", "-preset", "medium", "-crf", "18", str(out)])


def phone_clip(recording, start, end, seconds, out, bg, bezel, max_speedup):
    """画面録画の start〜end を、スマホの枠に入れて台本の秒数に合わせる。"""
    length = end - start
    speed = min(max(length / seconds, 1.0), max_speedup)
    screen = (f"[1:v]trim=start={start}:end={end},setpts=(PTS-STARTPTS)/{speed},fps={FPS},"
              f"scale={SCREEN_W}:{SCREEN_H}:flags=lanczos,tpad=stop_mode=clone:stop_duration={seconds}[s]")
    graph = (f"{screen};[0:v][s]overlay={PHONE_X + BEZEL}:{PHONE_Y + BEZEL}[a];"
             f"[a][2:v]overlay=0:0,trim=duration={seconds},format=yuv420p[v]")
    run(["-loop", "1", "-framerate", str(FPS), "-i", str(bg), "-i", str(recording),
         "-loop", "1", "-framerate", str(FPS), "-i", str(bezel),
         "-filter_complex", graph, "-map", "[v]", "-t", str(seconds),
         "-c:v", "libx264", "-preset", "medium", "-crf", "18", str(out)])
    return speed


def recording_ranges(rec_dir):
    """manifest.json から、各カットの録画ファイルと開始・終了時刻を取り出す。"""
    manifest = json.loads((Path(rec_dir) / "manifest.json").read_text(encoding="utf-8"))
    m = manifest["cut04_05"]
    ranges = {"cut04": (m["file"], m["marks"]["cut04"], m["marks"]["cut05"]),
              "cut05": (m["file"], m["marks"]["cut05"], m["marks"]["end"])}
    for name in ("cut06", "cut07", "cut08"):
        ranges[name] = (manifest[name]["file"], manifest[name]["marks"][name], manifest[name]["marks"]["end"])
    return ranges


# --- テロップ ---
def ass_time(t):
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def write_ass(path):
    """telops.csv から字幕ファイル（ASS）を作る。bottom=画面下の帯、title=画面中央の大きな文字。"""
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 0", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: bottom,{FONT_NAME},58,&H00FFFFFF,&H00FFFFFF,&H64202020,&H64202020,1,0,0,0,100,100,2,0,3,18,0,2,80,80,46,1",
        f"Style: title,{FONT_NAME},118,&H00FFFFFF,&H00FFFFFF,&H00202020,&H80000000,1,0,0,0,100,100,6,0,1,6,3,5,80,80,0,1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    with open(TELOPS, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            text = row["text"].replace("\n", "\\N")
            lines.append(f"Dialogue: 0,{ass_time(float(row['start']))},{ass_time(float(row['end']))},{row['style']},,0,0,0,,"
                         f"{{\\fad(250,250)}}{text}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def burn_telops(out_dir):
    out_dir = Path(out_dir)
    ass = out_dir / "telops.ass"
    write_ass(ass)
    fontdir = str(Path(FONT_CANDIDATES[0]).parent)
    run(["-i", str(out_dir / "promo_clean.mp4"), "-vf", f"subtitles={ass}:fontsdir={fontdir}",
         "-c:v", "libx264", "-preset", "medium", "-crf", "18", str(out_dir / "promo_telops.mp4")])
    print(f"テロップを合成しました: {out_dir / 'promo_telops.mp4'}")


def build(work_video, rec_dir, out_dir):
    out_dir = Path(out_dir)
    clean = out_dir / "clean"
    assets = out_dir / "assets"
    clean.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)
    background(assets / "background.png")
    phone_bezel(assets / "phone_frame.png")
    diagram(assets / "diagram.png")
    endcard(assets / "endcard.png")
    ranges = recording_ranges(rec_dir)

    report = []
    for name, seconds, kind in CUTS:
        out = clean / f"{name}.mp4"
        note = ""
        if kind == "footage_wide":
            footage_clip(work_video, seconds, out)
        elif kind == "footage_close":
            footage_clip(work_video, seconds, out, close=True)
        elif kind == "diagram":
            # 止め絵をゆっくり拡大すると、拡大の位置が1ドット単位でしか動かずガタついて見えるため、動かさない
            still_clip(assets / "diagram.png", seconds, out, zoom=0.0)
        elif kind == "endcard":
            still_clip(assets / "endcard.png", seconds, out, zoom=0.0)
        else:
            file, start, end = ranges[name]
            speed = phone_clip(file, start, end, seconds, out, assets / "background.png", assets / "phone_frame.png",
                               MAX_SPEEDUP.get(name, DEFAULT_MAX_SPEEDUP))
            note = f"録画 {end - start:.1f}秒 → 速さ {speed:.2f}倍"
        report.append(f"{name}: {seconds}秒 {kind} {note}")
        print(report[-1])

    listing = out_dir / "concat.txt"
    listing.write_text("".join(f"file '{(clean / f'{n}.mp4').resolve()}'\n" for n, _, _ in CUTS), encoding="utf-8")
    run(["-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(out_dir / "promo_clean.mp4")])
    print(f"テロップなしの完成版: {out_dir / 'promo_clean.mp4'}")
    burn_telops(out_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-video", help="カット1・2に使う作業映像")
    parser.add_argument("--rec", help="record_screens.py の出力フォルダ")
    parser.add_argument("--out", required=True, help="出力フォルダ")
    parser.add_argument("--telops-only", action="store_true", help="テロップの合成だけやり直す")
    args = parser.parse_args()
    if args.telops_only:
        burn_telops(args.out)
    else:
        build(args.work_video, args.rec, args.out)


if __name__ == "__main__":
    main()
