"""
紹介動画の画面録画（台本のカット4〜8）。アプリをこの場で起動し、スマホの大きさのブラウザで
台本どおりに操作しながら、カットごとに録画する。

- スマホの大きさ（390x844）で録画する。スマホの枠は compose_promo.py で付ける
- テロップは録画に入れない（compose_promo.py で後から合成する）
- タップ位置（指の位置の丸とタップの波紋）と、注目箇所の枠を overlay.js で重ねる
- 文字の入力は1文字ずつゆっくり見せる

音声認識（Whisper）とLLMは、この場では呼ばずに、Colabで実際に動かしたときの結果
（ご提供の録画に映っている内容）をそのまま返す。動画の変換・字幕・手順書PDFの作成・検索などは
アプリ本体（skill_transfer_cell.py）がそのまま動く。

使い方:
    python promo/record_screens.py --video 作業動画.mp4 --out 出力フォルダ [--chromium ブラウザのパス]
出力: 出力フォルダ/raw/cut04_05.webm など と manifest.json（各カットの開始・終了時刻）
"""
import argparse
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import threading
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CELL = REPO / "skill_transfer_cell.py"
OVERLAY = Path(__file__).resolve().parent / "overlay.js"
SERVER_MARKER = "# --- 13. サーバー起動"

PHONE = {"viewport": {"width": 390, "height": 844}, "device_scale_factor": 2,
         "is_mobile": True, "has_touch": True, "locale": "ja-JP"}
# 録画はブラウザの実寸（CSSピクセル）で撮られる。仕上がりのスマホ画面（約400x860）とほぼ同じ大きさ
VIDEO_SIZE = {"width": 390, "height": 844}

# --- Colabで実際に動かしたときの結果（ご提供の録画に映っている内容） ---
SPEECH = [("このブレーカーの", 0.0, 1.0), ("端子台に", 1.0, 1.8), ("電線の", 1.8, 2.4), ("結束してね。", 2.4, 3.6)]
RESULTS = {
    "電気工事": {
        "explainer": "",
        "procedure": {"steps": [{
            "title": "ブレーカーの端子台に電線を結束する",
            "description": "ブレーカーの端子台に電線を結束し、配線を整理します。",
            "start_segment": 0, "end_segment": 0}]},
    },
    "電気": {
        "explainer": "山田",
        "procedure": {"steps": [{
            "title": "ブレーカー端子台への電線結束",
            "description": "ブレーカーの端子台に電線を結束します。",
            "start_segment": 0, "end_segment": 0,
            "tools": [], "materials": ["電線"], "cautions": ["感電に注意すること"],
            "tips": ["しっかりと結束するのがコツ"]}]},
    },
}


def load_cell():
    """技能伝承のセルを、サーバー起動の手前（関数と設定の定義）まで読み込む。"""
    src = CELL.read_text(encoding="utf-8").split(SERVER_MARKER)[0]
    src = "\n".join("" if line.lstrip().startswith("!") else line for line in src.splitlines())
    module = types.ModuleType("skill_transfer_cell")
    exec(compile(src, str(CELL), "exec"), module.__dict__)
    return module


class Replay:
    """WhisperとLLMの代わりに、実際の実行結果を返す。delay 秒だけ待って、処理中の様子を見せる。"""

    def __init__(self):
        self.delay = 0.0

    # Whisperのモデルと同じ呼び出し方
    def transcribe(self, audio, **kwargs):
        time.sleep(self.delay)
        words = [{"word": w, "start": s, "end": e} for w, s, e in SPEECH]
        return {"segments": [{"start": 0.0, "end": SPEECH[-1][2], "text": "".join(w for w, _, _ in SPEECH),
                              "words": words, "no_speech_prob": 0.01, "avg_logprob": -0.2,
                              "compression_ratio": 1.1}]}

    # make_llm_fn と同じ呼び出し方（プロンプト → JSONの文字列）
    def __call__(self, prompt):
        time.sleep(self.delay)
        title = re.search(r"動画のタイトル: (.+)", prompt).group(1).strip()
        if prompt.startswith("# task: procedure"):
            return json.dumps(RESULTS[title]["procedure"], ensure_ascii=False)
        return json.dumps({"steps": [{"step_index": 0, "terms": []}]}, ensure_ascii=False)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def add_pdf_viewer(app, skill, ctx, work_dir):
    """
    カット7用: スマホで手順書PDFを開いたときの見た目（PDFを画像にして縦に並べる）。
    注意点・コツの位置に目印を置き、録画で枠を付けられるようにする。録画のためだけの画面。
    """
    from fastapi.responses import FileResponse, HTMLResponse

    def render(video_id):
        video = skill.get_skill_video(ctx.conn, video_id)
        folder = Path(work_dir) / f"pdf_{video_id}"
        if not folder.exists():
            folder.mkdir(parents=True)
            subprocess.run(["pdftoppm", "-png", "-r", "120", video["pdf_path"], str(folder / "page")], check=True)
        bbox = subprocess.run(["pdftotext", "-bbox-layout", video["pdf_path"], "-"],
                              capture_output=True, text=True, check=True).stdout
        return video, sorted(folder.glob("page*.png")), bbox

    def marks(bbox):
        """1ページ目の「注意点」「コツ」の欄の位置（ページに対する割合）。"""
        page = re.search(r'<page width="([\d.]+)" height="([\d.]+)"', bbox)
        pw, ph = float(page.group(1)), float(page.group(2))
        words = [(float(a), float(b), float(c), float(d), t) for a, b, c, d, t in
                 re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]*)</word>', bbox)]
        found = {}
        for label, key in [("注意点", "caution"), ("コツ", "tip")]:
            head = next((w for w in words if w[4] == label), None)
            if head is None:
                continue
            below = [w for w in words if w[1] > head[1] - 1 and w[1] < head[3] + 18 and w[0] >= head[0] - 2]
            x0 = head[0] - 4
            y0 = head[1] - 3
            x1 = max(w[2] for w in below) + 4
            y1 = max(w[3] for w in below) + 3
            found[key] = (x0 / pw, y0 / ph, (x1 - x0) / pw, (y1 - y0) / ph)
        return found

    @app.get("/promo/pdf/{video_id}", response_class=HTMLResponse)
    def promo_pdf(video_id: int):
        video, pages, bbox = render(video_id)
        boxes = "".join(
            f'<div id="mark-{k}" style="position:absolute;left:{x * 100}%;top:{y * 100}%;width:{w * 100}%;height:{h * 100}%"></div>'
            for k, (x, y, w, h) in marks(bbox).items())
        imgs = "".join(
            f'<div class="page" style="position:relative"><img src="/promo/pdf/{video_id}/{p.name}">{boxes if i == 0 else ""}</div>'
            for i, p in enumerate(pages))
        name = f"手順書_{video['title']}.pdf"
        return f"""<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{name}</title>
<style>body{{margin:0;background:#525659;font-family:sans-serif;overflow-x:hidden}}
.bar{{position:sticky;top:0;background:#323639;color:#fff;padding:12px 14px;font-size:15px;z-index:2}}
.page{{margin:10px 8px;box-shadow:0 2px 8px rgba(0,0,0,.5);transition:transform 1.4s ease-in-out}}
.page img{{width:100%;display:block}}</style></head>
<body><div class="bar">📄 {name}</div>{imgs}</body></html>"""

    @app.get("/promo/pdf/{video_id}/{name}")
    def promo_pdf_page(video_id: int, name: str):
        return FileResponse(Path(work_dir) / f"pdf_{video_id}" / Path(name).name)


def start_server(work_dir):
    import uvicorn
    from fastapi import FastAPI
    skill = load_cell()
    replay = Replay()
    media = Path(work_dir) / "media"
    if media.exists():
        shutil.rmtree(media)
    media.mkdir(parents=True)
    conn = sqlite3.connect(str(media / "skill_transfer.db"), check_same_thread=False)
    app = FastAPI()
    ctx = skill.register_skill_transfer(app, conn=conn, whisper_model=replay, llm_fn=replay,
                                        media_dir=str(media), run_in_background=True)
    add_pdf_viewer(app, skill, ctx, work_dir)
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}", skill, ctx, replay, server


def upload_directly(base, video_path, title, explainer):
    """録画の前に、すでに投稿済みの動画（電気工事）を用意しておく。"""
    import httpx
    with open(video_path, "rb") as f:
        res = httpx.post(f"{base}/skill/api/videos", data={"title": title, "explainer": explainer},
                         files={"file": (Path(video_path).name, f, "video/mp4")}, timeout=120)
    video_id = res.json()["video_id"]
    for _ in range(600):
        status = httpx.get(f"{base}/skill/api/videos/{video_id}").json()["status"]
        if status in ("done", "error"):
            assert status == "done", f"{title} の処理に失敗しました"
            return video_id
        time.sleep(0.2)
    raise TimeoutError(title)


class Director:
    """録画中の操作をまとめたもの。タップ位置・枠・ゆっくりした入力を見せながら操作する。"""

    def __init__(self, page):
        self.page = page
        self.t0 = time.monotonic()  # 録画はページを作った時から始まる
        self.marks = {}

    def mark(self, name):
        self.marks[name] = round(time.monotonic() - self.t0, 2)

    def wait(self, seconds):
        self.page.wait_for_timeout(int(seconds * 1000))

    def loc(self, target):
        return self.page.locator(target).first if isinstance(target, str) else target

    def scroll_to(self, target, block="center"):
        self.loc(target).evaluate(f"el => el.scrollIntoView({{behavior: 'smooth', block: '{block}'}})")
        self.wait(0.9)

    def center(self, target):
        b = self.loc(target).bounding_box()
        return b["x"] + b["width"] / 2, b["y"] + b["height"] / 2

    def move(self, target, ms=650):
        x, y = self.center(target)
        return self.move_to_point(x, y, ms)

    def move_to_point(self, x, y, ms=650):
        self.page.evaluate("([x, y, ms]) => window.__promo.moveTo(x, y, ms)", [x, y, ms])
        self.wait(ms / 1000 + 0.1)
        return x, y

    def tap(self, target, click=True):
        x, y = self.move(target)
        self.page.evaluate("([x, y]) => window.__promo.tap(x, y)", [x, y])
        self.wait(0.15)
        if click:
            self.loc(target).click()
        self.wait(0.45)

    def highlight(self, target, seconds=1.6, pad=6):
        b = self.loc(target).bounding_box()
        self.highlight_rect(b["x"], b["y"], b["width"], b["height"], seconds, pad)

    def highlight_rect(self, x, y, w, h, seconds=1.6, pad=6):
        self.page.evaluate("([x, y, w, h, ms, pad]) => window.__promo.highlight(x, y, w, h, ms, pad)",
                           [x, y, w, h, int(seconds * 1000), pad])
        self.wait(seconds + 0.35)

    def type_slowly(self, text, per_char=0.35):
        self.page.keyboard.type(text, delay=int(per_char * 1000))
        self.wait(0.4)


def take_upload(d, base, video_path):
    """カット4（投稿）とカット5（自動処理）を続けて撮る。"""
    page = d.page
    page.goto(f"{base}/skill#/upload")
    page.wait_for_selector("#upload-button")
    d.wait(0.8)
    d.mark("cut04")
    d.highlight("label:has-text('撮影する')", 1.2)
    d.highlight("label:has-text('ファイル選択')", 1.0)
    with page.expect_file_chooser() as chooser:
        d.tap("label:has-text('ファイル選択')")
    chooser.value.set_files(video_path)
    d.wait(0.5)
    d.highlight("#file-name", 1.2)
    d.tap("#title")
    d.type_slowly("電気")
    d.tap("#explainer")
    d.type_slowly("山田")
    d.highlight("#upload-button", 1.0)
    d.tap("#upload-button")
    d.mark("cut05")
    page.wait_for_selector(".steps-status")
    d.scroll_to(".steps-status")
    d.highlight(".steps-status", 3.0)
    page.wait_for_selector("text=動画を見る", timeout=120000)
    d.wait(0.6)
    d.highlight("text=動画を見る", 1.6)
    d.mark("end")


def take_player(d, base, video_id):
    """カット6: 字幕つき再生、手順・注意点・コツ、タップでその場面へ、文字起こし全文。"""
    page = d.page
    page.goto(f"{base}/skill#/video/{video_id}")
    page.wait_for_selector("#player")
    page.wait_for_function("document.getElementById('player').readyState >= 2", timeout=30000)
    d.wait(0.8)
    d.mark("cut06")
    d.highlight("#player", 1.2)
    d.tap("#player", click=False)
    page.evaluate("document.getElementById('player').play()")
    # 指の丸が字幕やボタンの文字に重ならないよう、ボタンの並びの右端の余白へ逃がす
    t = d.loc(".player-tools").bounding_box()
    d.move_to_point(t["x"] + t["width"] - 24, t["y"] + t["height"] / 2, ms=450)
    d.wait(0.6)
    b = d.loc("#player").bounding_box()
    d.highlight_rect(b["x"] + 8, b["y"] + b["height"] * 0.33, b["width"] - 16, b["height"] * 0.24, 1.8)  # 字幕
    page.wait_for_function("document.getElementById('player').ended", timeout=15000)
    d.scroll_to(".step-card", block="start")
    d.wait(0.4)
    d.highlight(".step-body", 2.4)
    d.tap(".step-card .step-head")
    d.wait(1.6)
    d.scroll_to("details summary", block="center")
    d.tap("details summary")
    d.wait(0.4)
    d.highlight(".transcript p", 1.6)
    d.mark("end")


def take_pdf(d, base, video_id):
    """カット7: 手順書PDFを開いて、写真・注意点・コツを見せる。"""
    page = d.page
    page.goto(f"{base}/skill#/video/{video_id}")
    page.wait_for_selector("#pdf-link")
    d.wait(0.8)
    d.mark("cut07")
    d.highlight("#pdf-link", 1.2)
    d.tap("#pdf-link", click=False)  # スマホではPDFが開く。ここでは同じ見た目の画面に移る
    page.goto(f"{base}/promo/pdf/{video_id}")
    page.wait_for_selector(".page img")
    page.wait_for_function("Array.from(document.images).every(i => i.complete)")
    d.wait(1.2)
    d.highlight(".page img", 1.6, pad=2)
    # スマホで指で広げるように、注意点・コツのあたりを拡大する
    page.evaluate("""() => {
        const page = document.querySelector('.page');
        const marks = [...page.querySelectorAll('[id^=mark-]')];
        const p = page.getBoundingClientRect();
        const r = marks.map(m => m.getBoundingClientRect());
        const cx = (Math.min(...r.map(b => b.left)) + Math.max(...r.map(b => b.right))) / 2 - p.left;
        const cy = (Math.min(...r.map(b => b.top)) + Math.max(...r.map(b => b.bottom))) / 2 - p.top;
        page.style.transformOrigin = `${cx}px ${cy}px`;
        page.style.transform = 'scale(2.6)';
    }""")
    d.wait(1.8)
    for key in ("caution", "tip"):
        if page.locator(f"#mark-{key}").count():
            d.highlight(f"#mark-{key}", 2.0, pad=6)
    d.wait(1.0)
    d.mark("end")


def take_search(d, base):
    """カット8: 「端子台」「電線」で検索し、見つかった場面から再生する。"""
    page = d.page
    page.goto(f"{base}/skill#/")
    page.wait_for_selector("#search-input")
    d.wait(0.8)
    d.mark("cut08")
    d.tap("#search-input")
    d.type_slowly("端子台")
    d.tap(".search-form button")
    page.wait_for_selector("#search-results .search-result")
    d.wait(0.6)
    d.highlight("#search-results .hits", 2.0)
    d.scroll_to("#search-input", block="center")
    d.tap("#search-input")
    page.keyboard.press("Control+A")
    page.keyboard.press("Backspace")
    d.wait(0.3)
    d.type_slowly("電線")
    d.tap(".search-form button")
    page.wait_for_selector("text=「電線」の検索結果")
    d.wait(0.6)
    d.highlight("#search-results .hits", 2.0)
    d.tap("#search-results a.hit:has-text('字幕')")
    page.wait_for_selector("#player")
    d.wait(1.8)
    d.mark("end")


def find_chromium():
    for path in [os.environ.get("PROMO_CHROMIUM"), "/opt/pw-browsers/chromium"]:
        if path and os.path.exists(path):
            return path
    return None


def record(take, name, browser, out_dir, *args):
    raw = Path(out_dir) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    context = browser.new_context(**PHONE, record_video_dir=str(raw / "tmp"), record_video_size=VIDEO_SIZE)
    context.add_init_script(path=str(OVERLAY))
    page = context.new_page()
    d = Director(page)
    take(d, *args)
    video = page.video
    context.close()
    dst = raw / f"{name}.webm"
    shutil.move(video.path(), dst)
    print(f"録画しました: {dst} {d.marks}")
    return {"file": str(dst), "marks": d.marks}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="アプリに投稿する作業動画")
    parser.add_argument("--out", required=True, help="出力フォルダ")
    parser.add_argument("--chromium", default=find_chromium(), help="録画に使うChromium")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    base, skill, ctx, replay, server = start_server(out / "app")
    upload_directly(base, args.video, "電気工事", RESULTS["電気工事"]["explainer"])
    replay.delay = 2.5  # 録画中は処理の進み具合が見えるように

    from playwright.sync_api import sync_playwright
    manifest = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chromium,
                                    args=["--autoplay-policy=no-user-gesture-required"])
        manifest["cut04_05"] = record(take_upload, "cut04_05", browser, out, base, args.video)
        video_id = 2  # いま投稿した「電気」
        manifest["cut06"] = record(take_player, "cut06", browser, out, base, video_id)
        manifest["cut07"] = record(take_pdf, "cut07", browser, out, base, video_id)
        manifest["cut08"] = record(take_search, "cut08", browser, out, base)
        browser.close()
    server.should_exit = True
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"manifest: {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
