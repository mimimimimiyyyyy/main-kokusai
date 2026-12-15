"""
使い方の紹介動画を組み立てる（参考: ホテル_メニュー開発.mp4 の作り）。

構成: タイトル → ① 投稿する（スマホ）→ ② 見て学ぶ（スマホ）→ ③ 探す（スマホ）
→ ③の補足 タグを整える（PC・短め）→ ③ 言葉で探す（スマホ）→ タイトル
- スマホの場面: スマホを右に大きく置き、左に「段階の札・役割・区切り線・説明文」
- PCの場面: 画面を影付きのカードで大きく見せ、下に「段階の札・説明文」
- 待ち時間（AIの自動処理）は早送りし、「▶▶ 早送り ×N」の札を出す

説明文（テロップ）は録画に入っていない。telops.csv の文言を、録画で記録した時刻に合わせて合成する。
文言を直すときは telops.csv を書き換えて `--telops-only` で合成だけやり直す（録画し直しは不要）。

使い方:
    python promo/compose_promo.py --rec 録画フォルダ --out 出力フォルダ
    python promo/compose_promo.py --rec 録画フォルダ --out 出力フォルダ --telops-only
出力: promo.mp4（説明文あり）、promo_clean.mp4（説明文・早送りの札なし）
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
TELOPS = HERE / "telops.csv"
W, H, FPS = 1920, 1080, 30
TAKES = ["post", "watch", "find", "tags", "search"]
TITLE_SECONDS = 4.0
FF_TARGET_SECONDS = 4.0  # 待ち時間は、この秒数まで早送りする
FADE = 0.25

# 色（参考動画に合わせる）
BG = (235, 240, 241)
TITLE_BG = (236, 238, 241)
PILL = (63, 101, 128)
INK = (30, 42, 53)
SUB = (79, 91, 102)
RULE = (200, 208, 213)

FONT_BOLD = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf"]

# スマホの場面: スマホは右（録画 390x844 を 1.11 倍）
PHONE_SCREEN = (433, 937)
PHONE_BEZEL = 18
PHONE_POS = (1180, 53)
# PCの場面: 画面のカード（録画 1200x675 を 1.36 倍）
PC_CARD = (144, 22, 1632, 918)


def font(size):
    for path in FONT_BOLD:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    raise SystemExit("日本語フォントが見つかりません")


def run(args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def load_telops():
    with open(TELOPS, encoding="utf-8") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


# --- 描画 ---
def pill(draw, x, y, text, size, pad_x, height):
    f = font(size)
    w = draw.textlength(text, font=f) + pad_x * 2
    draw.rounded_rectangle([x, y, x + w, y + height], radius=height // 2, fill=PILL)
    draw.text((x + pad_x, y + height / 2), text, font=f, fill="white", anchor="lm")
    return x + w


def wrap(draw, text, f, width):
    """
    説明文を折り返す。言葉の途中で切れないよう、「、」「。」の後ろで改行する
    （それでも1行に入らないときだけ、文字の途中で折り返す）。CSVの \\n でも改行できる。
    """
    import re
    lines = []
    for part in text.replace("\\n", "\n").split("\n"):
        line = ""
        for chunk in [c for c in re.split(r"(?<=[、。])", part) if c]:
            if draw.textlength(line + chunk, font=f) <= width:
                line += chunk
                continue
            if line:
                lines.append(line)
                line = ""
            for ch in chunk:
                if draw.textlength(line + ch, font=f) > width and line:
                    lines.append(line)
                    line = ch
                else:
                    line += ch
        lines.append(line)
    return lines


def caption_phone(row, path):
    """スマホの場面の左側: 段階の札・役割・区切り線・説明文。"""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    right = pill(draw, 150, 150, row["label"], 44, 30, 72)
    if row["role"]:
        draw.text((right + 22, 186), row["role"], font=font(40), fill=SUB, anchor="lm")
    draw.line([(150, 250), (1010, 250)], fill=RULE, width=3)
    f = font(60)
    for i, line in enumerate(wrap(draw, row["text"], f, 940)):
        draw.text((150, 300 + i * 90), line, font=f, fill=INK)
    img.save(path)


def caption_pc(row, path):
    """PCの場面の下: 段階の札・役割・説明文。"""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    right = pill(draw, PC_CARD[0], 985, row["label"], 34, 24, 56)
    if row["role"]:
        f = font(32)
        draw.text((right + 18, 1013), row["role"], font=f, fill=SUB, anchor="lm")
        right += 18 + draw.textlength(row["role"], font=f)
    draw.text((right + 26, 1013), row["text"], font=font(44), fill=INK, anchor="lm")
    img.save(path)


def ff_badge(text, center, path):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    f = font(36)
    w = draw.textlength(text, font=f) + 64
    x, y = center[0] - w / 2, center[1] - 34
    draw.rounded_rectangle([x, y, x + w, y + 68], radius=34, fill=(40, 52, 64, 225))
    draw.text((center[0], center[1]), text, font=f, fill="white", anchor="mm")
    img.save(path)


def plain(color, path):
    Image.new("RGB", (W, H), color).save(path)


def phone_frame(path):
    """スマホの枠と影（画面の部分は透明）。"""
    sw, sh = PHONE_SCREEN
    pw, ph = sw + PHONE_BEZEL * 2, sh + PHONE_BEZEL * 2
    x0, y0 = PHONE_POS
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle([x0 + 6, y0 + 22, x0 + pw + 6, y0 + ph + 22], radius=70, fill=(20, 30, 40, 70))
    img.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(22)))
    body = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(body).rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=66, fill=(28, 31, 35, 255))
    img.alpha_composite(body)
    hole = Image.new("L", (W, H), 0)
    ImageDraw.Draw(hole).rounded_rectangle([x0 + PHONE_BEZEL, y0 + PHONE_BEZEL, x0 + PHONE_BEZEL + sw,
                                            y0 + PHONE_BEZEL + sh], radius=48, fill=255)
    img.paste((0, 0, 0, 0), (0, 0), hole)
    img.save(path)


def pc_shadow(path):
    x, y, w, h = PC_CARD
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(img).rectangle([x + 4, y + 16, x + w + 4, y + h + 16], fill=(20, 30, 40, 60))
    img = img.filter(ImageFilter.GaussianBlur(20))
    img.save(path)


def title_card(telops, path):
    """タイトル: PROTOTYPE DEMO・アプリ名・段階の札（①→②→③→④）。"""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    row = telops["title"]
    draw.text((180, 398), row["label"], font=font(36), fill=PILL, anchor="ls")
    draw.text((180, 540), row["text"], font=font(104), fill=INK, anchor="ls")
    labels = []
    for r in telops.values():
        if r["id"] != "title" and r["label"] not in labels:
            labels.append(r["label"])
    x = 180
    for i, label in enumerate(labels):
        x = pill(draw, x, 630, label, 38, 30, 74)
        if i < len(labels) - 1:
            draw.text((x + 38, 667), "→", font=font(36), fill=(150, 160, 168), anchor="mm")
            x += 76
    img.save(path)


# --- 時間の扱い（早送りした部分の前後で、説明文の時刻をずらす） ---
def segments(take):
    m = take["marks"]
    if "ff_start" in m:
        speed = (m["ff_end"] - m["ff_start"]) / FF_TARGET_SECONDS
        return [(m["start"], m["ff_start"], 1.0), (m["ff_start"], m["ff_end"], speed), (m["ff_end"], m["end"], 1.0)]
    return [(m["start"], m["end"], 1.0)]


def remap(t, segs):
    out = 0.0
    for a, b, speed in segs:
        if t <= b:
            return out + max(t - a, 0) / speed
        out += (b - a) / speed
    return out


def take_screen(take, path):
    """録画から使う部分を切り出し、待ち時間を早送りする。"""
    segs = segments(take)
    parts = "".join(f"[0:v]trim=start={a}:end={b},setpts=(PTS-STARTPTS)/{s},fps={FPS}[p{i}];" for i, (a, b, s) in enumerate(segs))
    graph = parts + "".join(f"[p{i}]" for i in range(len(segs))) + f"concat=n={len(segs)}:v=1:a=0[v]"
    run(["-i", take["file"], "-filter_complex", graph, "-map", "[v]", "-c:v", "libx264", "-preset", "medium", "-crf", "16", str(path)])
    return segs


def compose_take(name, take, screen, assets, telops, out, with_telops):
    segs = segments(take)
    duration = remap(take["marks"]["end"], segs)
    phone = take["device"] == "phone"
    inputs = ["-loop", "1", "-framerate", str(FPS), "-i", str(assets / "bg.png"), "-i", str(screen)]
    if phone:
        sx, sy = PHONE_POS[0] + PHONE_BEZEL, PHONE_POS[1] + PHONE_BEZEL
        scale = f"scale={PHONE_SCREEN[0]}:{PHONE_SCREEN[1]}:flags=lanczos"
        inputs += ["-loop", "1", "-framerate", str(FPS), "-i", str(assets / "phone_frame.png")]
        graph = f"[1:v]{scale}[s];[0:v][s]overlay={sx}:{sy}[a];[a][2:v]overlay=0:0[b0]"
    else:
        x, y, w, h = PC_CARD
        inputs += ["-loop", "1", "-framerate", str(FPS), "-i", str(assets / "pc_shadow.png")]
        graph = f"[1:v]scale={w}:{h}:flags=lanczos[s];[0:v][2:v]overlay=0:0[a];[a][s]overlay={x}:{y}[b0]"
    label = "b0"
    n = 3
    if with_telops:
        caps = take["captions"]
        for i, (cid, t) in enumerate(caps):
            start = remap(t, segs)
            end = remap(caps[i + 1][1], segs) if i + 1 < len(caps) else duration
            png = assets / f"cap_{name}_{i}.png"
            (caption_phone if phone else caption_pc)(telops[cid], png)
            inputs += ["-loop", "1", "-framerate", str(FPS), "-i", str(png)]
            fade_in = f"fade=t=in:st={start:.2f}:d={FADE}:alpha=1" if i > 0 else f"fade=t=in:st=0:d=0.01:alpha=1"
            graph += (f";[{n}:v]format=rgba,{fade_in},fade=t=out:st={max(end - FADE, start):.2f}:d={FADE}:alpha=1[c{n}];"
                      f"[{label}][c{n}]overlay=0:0:enable='between(t,{start:.2f},{end:.2f})'[b{n}]")
            label, n = f"b{n}", n + 1
        if len(segs) == 3:
            a, b = remap(segs[1][0], segs), remap(segs[1][1], segs)
            center = ((PHONE_POS[0] + PHONE_BEZEL + PHONE_SCREEN[0] / 2, PHONE_POS[1] + 560) if phone
                      else (PC_CARD[0] + PC_CARD[2] / 2, PC_CARD[1] + PC_CARD[3] / 2))
            png = assets / f"ff_{name}.png"
            ff_badge(f"▶▶ 早送り ×{round(segs[1][2])}", center, png)
            inputs += ["-loop", "1", "-framerate", str(FPS), "-i", str(png)]
            graph += f";[{label}][{n}:v]overlay=0:0:enable='between(t,{a:.2f},{b:.2f})'[b{n}]"
            label, n = f"b{n}", n + 1
    graph += f";[{label}]format=yuv420p[v]"
    run([*inputs, "-filter_complex", graph, "-map", "[v]", "-t", f"{duration:.2f}",
         "-c:v", "libx264", "-preset", "medium", "-crf", "18", str(out)])
    return duration


def compose_title(assets, telops, out, fade_out, with_telops):
    """タイトル画面。最初は最後に文字が消え、最後は文字が出てくる。"""
    title_card(telops, assets / "title.png")
    fade = (f"fade=t=out:st={TITLE_SECONDS - 0.7}:d=0.7:alpha=1" if fade_out else "fade=t=in:st=0:d=0.7:alpha=1")
    if with_telops:
        graph = f"[1:v]format=rgba,{fade}[t];[0:v][t]overlay=0:0,format=yuv420p[v]"
        inputs = ["-loop", "1", "-framerate", str(FPS), "-i", str(assets / "title_bg.png"),
                  "-loop", "1", "-framerate", str(FPS), "-i", str(assets / "title.png")]
    else:
        graph = "[0:v]format=yuv420p[v]"
        inputs = ["-loop", "1", "-framerate", str(FPS), "-i", str(assets / "title_bg.png")]
    run([*inputs, "-filter_complex", graph, "-map", "[v]", "-t", str(TITLE_SECONDS),
         "-c:v", "libx264", "-preset", "medium", "-crf", "18", str(out)])


def build(rec_dir, out_dir, telops_only):
    rec_dir, out_dir = Path(rec_dir), Path(out_dir)
    assets = out_dir / "assets"
    parts = out_dir / "parts"
    assets.mkdir(parents=True, exist_ok=True)
    parts.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((rec_dir / "manifest.json").read_text(encoding="utf-8"))
    telops = load_telops()
    plain(BG, assets / "bg.png")
    plain(TITLE_BG, assets / "title_bg.png")
    phone_frame(assets / "phone_frame.png")
    pc_shadow(assets / "pc_shadow.png")

    for name in TAKES:
        screen = parts / f"screen_{name}.mp4"
        if not (telops_only and screen.exists()):
            take_screen(manifest[name], screen)

    for with_telops, out_name in [(True, "promo.mp4"), (False, "promo_clean.mp4")]:
        suffix = "" if with_telops else "_clean"
        files = [parts / f"title_open{suffix}.mp4"]
        compose_title(assets, telops, files[0], fade_out=True, with_telops=with_telops)
        for name in TAKES:
            f = parts / f"{name}{suffix}.mp4"
            seconds = compose_take(name, manifest[name], parts / f"screen_{name}.mp4", assets, telops, f, with_telops)
            print(f"{name}: {seconds:.1f}秒")
            files.append(f)
        files.append(parts / f"title_close{suffix}.mp4")
        compose_title(assets, telops, files[-1], fade_out=False, with_telops=with_telops)
        listing = parts / f"concat{suffix}.txt"
        listing.write_text("".join(f"file '{f.resolve()}'\n" for f in files), encoding="utf-8")
        run(["-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(out_dir / out_name)])
        print(f"作りました: {out_dir / out_name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rec", required=True, help="record_screens.py の出力フォルダ")
    parser.add_argument("--out", required=True, help="出力フォルダ")
    parser.add_argument("--telops-only", action="store_true", help="録画の切り出しは作り直さず、説明文の合成だけやり直す")
    args = parser.parse_args()
    build(args.rec, args.out, args.telops_only)


if __name__ == "__main__":
    main()
