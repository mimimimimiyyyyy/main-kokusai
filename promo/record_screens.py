"""
紹介動画の画面録画。アプリをこの場で起動し、ブラウザで使い方どおりに操作しながら録画する。

- 録画は5本: ① 投稿する（スマホ）、② 見て学ぶ（スマホ）、③ 探す（スマホ）、
  ③の補足 タグを整える（PC・短め）、③ 言葉で探す（スマホ）
- スマホの場面はスマホの大きさ（390x844）、PCの場面は 1200x675 で録画する。枠は compose_promo.py で付ける
- 説明文（テロップ）は録画に入れない。各説明文を出し始める時刻を manifest.json に記録し、
  compose_promo.py が telops.csv の文言を後から合成する
- タップ位置（スマホは指の丸、PCはマウスの矢印）と、注目箇所の枠を overlay.js で重ねる
- 文字の入力は1文字ずつゆっくり見せる

音声認識（Whisper）とLLMは、この場では呼ばない。
- 文字起こし・手順書の文面: Colabで実際に動かしたときの結果（ご提供の録画に映っている内容）
- タグの元になる言葉と作業の種類の選択: デモ用に用意したもの（動画に出てくる言葉）
タグ一覧はセルの初期データ（電気工事などを含む）をそのまま使う。
動画の変換・字幕・手順書PDFの作成・タグの照合・検索などは、アプリ本体（skill_transfer_cell.py）がそのまま動く。

使い方:
    python promo/record_screens.py --video 作業動画.mp4 --out 出力フォルダ [--chromium ブラウザのパス]
出力: 出力フォルダ/raw/*.webm と manifest.json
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
PC = {"viewport": {"width": 1200, "height": 675}, "device_scale_factor": 1, "locale": "ja-JP"}

VIDEO_TITLE = "端子台への電線の結束"
EXPLAINER = "山田"

# --- 文字起こし・手順書: Colabで実際に動かしたときの結果 ---
SPEECH = [("このブレーカーの", 0.0, 1.0), ("端子台に", 1.0, 1.8), ("電線の", 1.8, 2.4), ("結束してね。", 2.4, 3.6)]
PROCEDURE = {"steps": [{
    "title": "ブレーカー端子台への電線結束",
    "description": "ブレーカーの端子台に電線を結束します。",
    "start_segment": 0, "end_segment": 0,
    "tools": [], "materials": ["電線"], "cautions": ["感電に注意すること"],
    "tips": ["しっかりと結束するのがコツ"]}]}

# --- デモ用: 動画から拾われる言葉と、作業の種類の選択 ---
TAG_TERMS = {"steps": [{"step_index": 0, "terms": [
    {"word": "端子台への結束", "category": "作業"}, {"word": "電線", "category": "資材"},
    {"word": "ドライバー", "category": "道具"}, {"word": "感電", "category": "安全"},
    {"word": "ビニールテープ", "category": "資材"}]}]}  # ビニールテープはタグ一覧に無いので新タグ候補になる
WORK_TYPE = {"work_type": "配線接続", "new_work_type": ""}


def load_cell():
    """技能伝承のセルを、サーバー起動の手前（関数と設定の定義）まで読み込む。"""
    src = CELL.read_text(encoding="utf-8").split(SERVER_MARKER)[0]
    src = "\n".join("" if line.lstrip().startswith("!") else line for line in src.splitlines())
    module = types.ModuleType("skill_transfer_cell")
    exec(compile(src, str(CELL), "exec"), module.__dict__)
    return module


class Replay:
    """WhisperとLLMの代わり。delay 秒だけ待って、処理中の様子を見せる。"""

    def __init__(self):
        self.delay = 0.0

    def transcribe(self, audio, **kwargs):  # Whisperのモデルと同じ呼び出し方
        time.sleep(self.delay)
        words = [{"word": w, "start": s, "end": e} for w, s, e in SPEECH]
        return {"segments": [{"start": 0.0, "end": SPEECH[-1][2], "text": "".join(w for w, _, _ in SPEECH),
                              "words": words, "no_speech_prob": 0.01, "avg_logprob": -0.2,
                              "compression_ratio": 1.1}]}

    def __call__(self, prompt):  # make_llm_fn と同じ呼び出し方（プロンプト → JSONの文字列）
        time.sleep(self.delay)
        if prompt.startswith("# task: procedure"):
            data = PROCEDURE
        elif prompt.startswith("# task: work_type"):
            data = WORK_TYPE
        else:
            data = TAG_TERMS
        return json.dumps(data, ensure_ascii=False)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def add_pdf_viewer(app, skill, ctx, work_dir):
    """
    スマホで手順書PDFを開いたときの見た目（PDFを画像にして縦に並べる）。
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
            below = [w for w in words if head[1] - 1 < w[1] < head[3] + 18 and w[0] >= head[0] - 2]
            x0, y0 = head[0] - 4, head[1] - 3
            x1, y1 = max(w[2] for w in below) + 4, max(w[3] for w in below) + 3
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
    if Path(work_dir).exists():
        shutil.rmtree(work_dir)
    media.mkdir(parents=True)
    conn = sqlite3.connect(str(media / "skill_transfer.db"), check_same_thread=False)
    app = FastAPI()
    ctx = skill.register_skill_transfer(app, conn=conn, whisper_model=replay, llm_fn=replay,
                                        media_dir=str(media), run_in_background=True)
    add_pdf_viewer(app, skill, ctx, work_dir)
    seed_past_videos(ctx.conn)
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}", replay, server


# 「投稿した動画がたまっていく」様子を見せるための、これまでに投稿された動画（一覧に出すだけ）
PAST_VIDEOS = [
    ("型枠の建て込み", "佐藤", "2026-11-18 10:12:00", "型枠組立"),
    ("鉄筋の結束", "鈴木", "2026-11-25 14:40:00", "鉄筋結束"),
    ("石膏ボードの張り方", "田中", "2026-12-02 09:05:00", "ボード張り"),
]


def seed_past_videos(conn):
    for title, explainer, created, work in PAST_VIDEOS:
        video_id = conn.execute(
            "INSERT INTO skill_videos (title, explainer, filename, status, duration, created, updated) VALUES (?,?,?,?,?,?,?)",
            (title, explainer, f"{title}.mp4", "done", 180.0, created, created)).lastrowid
        tag_id = conn.execute("SELECT id FROM skill_tags WHERE name=?", (work,)).fetchone()[0]
        conn.execute(
            "INSERT INTO skill_annotations (video_id, layer, label, tag_id, source, created) VALUES (?,?,?,?,?,?)",
            (video_id, "video_tag", work, tag_id, "llm", created))
    conn.commit()


def video_id_by_title(base, title):
    import httpx
    videos = httpx.get(f"{base}/skill/api/videos").json()["videos"]
    return next(v["video_id"] for v in videos if v["title"] == title)


def tag_ids_by_name(base):
    import httpx
    return {t["name"]: t["tag_id"] for t in httpx.get(f"{base}/skill/api/tags").json()["tags"]}


class Director:
    """録画中の操作をまとめたもの。タップ位置・枠・ゆっくりした入力を見せながら操作する。"""

    def __init__(self, page):
        self.page = page
        self.t0 = time.monotonic()  # 録画はページを作った時から始まる
        self.marks = {}
        self.captions = []

    def now(self):
        return round(time.monotonic() - self.t0, 2)

    def mark(self, name):
        self.marks[name] = self.now()

    def caption(self, caption_id):
        """ここから説明文 caption_id（telops.csv の id）を出す。"""
        self.captions.append([caption_id, self.now()])

    def wait(self, seconds):
        self.page.wait_for_timeout(int(seconds * 1000))

    def loc(self, target):
        return self.page.locator(target).first if isinstance(target, str) else target

    def scroll_to(self, target, block="center"):
        self.loc(target).evaluate(f"el => el.scrollIntoView({{behavior: 'smooth', block: '{block}'}})")
        self.wait(0.9)

    def scroll_top(self):
        self.page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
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

    def type_slowly(self, text, per_char=0.3):
        self.page.keyboard.type(text, delay=int(per_char * 1000))
        self.wait(0.4)


# --- ① 投稿する（スマホ・熟練者） ---
def take_post(d, base, video_path):
    page = d.page
    page.goto(f"{base}/skill#/upload")
    page.wait_for_selector("#upload-button")
    d.wait(0.6)
    d.mark("start")
    d.caption("post_shoot")
    d.wait(0.6)
    d.highlight("label:has-text('撮影する')", 2.2)
    d.caption("post_select")
    with page.expect_file_chooser() as chooser:
        d.tap("label:has-text('ファイル選択')")
    chooser.value.set_files(video_path)
    d.wait(0.4)
    d.highlight("#file-name", 1.4)
    d.caption("post_title")
    d.tap("#title")
    d.type_slowly(VIDEO_TITLE)
    d.tap("#explainer")
    d.type_slowly(EXPLAINER)
    d.highlight("#upload-button", 0.9)
    d.tap("#upload-button")
    d.caption("post_auto")
    page.wait_for_selector(".steps-status")
    d.scroll_to(".steps-status")
    d.mark("ff_start")  # ここから処理が終わるまで、早送りで見せる
    page.wait_for_selector("text=動画を見る", timeout=120000)
    d.mark("ff_end")
    d.wait(0.5)
    d.caption("post_done")
    d.highlight(".steps-status", 1.4)
    d.highlight("text=動画を見る", 1.4)
    d.mark("end")


# --- ② 見て学ぶ（スマホ・若手） ---
def take_watch(d, base, video_id):
    page = d.page
    # たまっている動画の一覧から、見たい動画を選ぶ
    page.goto(f"{base}/skill#/list")
    page.wait_for_function("document.querySelectorAll('#video-list .video-card').length >= 4")
    d.wait(0.6)
    d.mark("start")
    d.caption("watch_stock")
    d.wait(0.4)
    d.highlight("#video-list", 2.4)
    d.tap(f"#video-list .video-card[href='#/video/{video_id}']")
    page.wait_for_selector("#player")
    page.wait_for_function("document.getElementById('player').readyState >= 2", timeout=30000)
    d.wait(0.6)
    d.caption("watch_subtitle")
    d.wait(0.4)
    d.tap("#player", click=False)
    page.evaluate("document.getElementById('player').play()")
    # 指の丸が字幕やボタンの文字に重ならないよう、ボタンの並びの右端の余白へ逃がす
    t = d.loc(".player-tools").bounding_box()
    d.move_to_point(t["x"] + t["width"] - 24, t["y"] + t["height"] / 2, ms=450)
    d.wait(0.3)
    b = d.loc("#player").bounding_box()
    d.highlight_rect(b["x"] + 8, b["y"] + b["height"] * 0.33, b["width"] - 16, b["height"] * 0.24, 1.8)
    page.wait_for_function("document.getElementById('player').ended", timeout=15000)
    d.caption("watch_steps")
    d.scroll_to(".step-card", block="start")
    d.wait(0.3)
    d.highlight(".step-body", 2.4)
    d.caption("watch_seek")
    d.tap(".step-card .step-head")
    d.wait(2.2)
    d.caption("watch_pdf")
    d.scroll_top()
    d.highlight("#pdf-link", 1.0)
    d.tap("#pdf-link", click=False)  # スマホではPDFが開く。ここでは同じ見た目の画面に移る
    page.goto(f"{base}/promo/pdf/{video_id}")
    page.wait_for_selector(".page img")
    page.wait_for_function("Array.from(document.images).every(i => i.complete)")
    d.wait(1.0)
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
            d.highlight(f"#mark-{key}", 1.8, pad=6)
    d.wait(0.6)
    d.mark("end")


# --- ③ 探す: 作業の種類・タグ（スマホ・若手） ---
def take_find(d, base):
    page = d.page
    page.goto(f"{base}/skill#/")
    page.wait_for_selector(".work-grid a")
    d.wait(0.6)
    d.mark("start")
    d.caption("find_browse")
    d.wait(0.5)
    d.tap(".work-grid a:has-text('設備工事')")
    page.wait_for_selector(".work-grid a:has-text('電気工事')")
    d.wait(0.5)
    d.tap(".work-grid a:has-text('電気工事')")
    page.wait_for_selector(".work-grid a:has-text('配線接続')")
    d.wait(0.5)
    d.tap(".work-grid a:has-text('配線接続')")
    page.wait_for_selector("#video-list .video-card")
    d.wait(0.6)
    d.caption("find_tag")
    d.tap(".tag-filter:has-text('感電防止')")
    page.wait_for_selector(".tag-filter.selected")
    d.wait(0.5)
    d.highlight(".tag-filter.selected", 1.0)
    d.highlight("#video-list .video-card", 1.4)
    d.mark("end")


# --- ③ 言葉で探す（スマホ・若手） ---
def take_search(d, base):
    page = d.page
    page.goto(f"{base}/skill#/")
    page.wait_for_selector(".work-grid a")
    d.wait(0.6)
    d.mark("start")
    d.caption("find_search")
    d.tap("header a[title='検索']")
    page.wait_for_selector("#search-input")
    d.tap("#search-input")
    d.type_slowly("端子台")
    d.tap(".search-form button")
    page.wait_for_selector("#search-results .search-result")
    d.wait(0.5)
    d.highlight("#search-results .hits", 2.0)
    d.caption("find_jump")
    d.tap("#search-results a.hit:has-text('字幕')")
    page.wait_for_selector("#player")
    page.wait_for_function("document.getElementById('player').readyState >= 2", timeout=30000)
    page.evaluate("document.getElementById('player').currentTime = 0; document.getElementById('player').play()")
    t = d.loc(".player-tools").bounding_box()
    d.move_to_point(t["x"] + t["width"] - 24, t["y"] + t["height"] / 2, ms=450)
    page.wait_for_function("document.getElementById('player').ended", timeout=15000)
    d.wait(0.8)
    d.mark("end")


# --- ③の補足: タグを整える（PC・管理者。短め） ---
def take_tags(d, base, tag_ids):
    page = d.page
    page.goto(f"{base}/skill#/tags")
    page.wait_for_selector("text=新タグ候補")
    d.wait(0.6)
    d.mark("start")
    d.caption("tags_candidate")
    d.wait(0.3)
    d.highlight("tr[id^=candidate-]", 1.4)
    d.tap("tr[id^=candidate-] >> text=新しいタグにする")
    d.wait(0.3)
    d.tap("select[id^=adopt-category-]", click=False)
    page.select_option("select[id^=adopt-category-]", "資材")
    d.wait(0.3)
    d.tap("text=採用する")
    page.wait_for_selector("text=採用しました")
    d.wait(0.6)
    d.caption("tags_alias")
    row = f"#tag-row-{tag_ids['配線接続']}"
    d.scroll_to(row)
    d.tap(f"{row} >> text=編集")
    d.wait(0.9)  # 編集フォームまで画面が動く
    d.tap("#tag-aliases")
    page.keyboard.press("End")
    d.type_slowly("|電線の結束", per_char=0.3)
    d.tap("#tag-save")
    page.wait_for_selector("text=タグを保存しました")
    d.wait(0.3)
    d.highlight(".notice", 0.9)
    d.mark("end")


def find_chromium():
    for path in [os.environ.get("PROMO_CHROMIUM"), "/opt/pw-browsers/chromium"]:
        if path and os.path.exists(path):
            return path
    return None


def record(take, name, browser, out_dir, device, pointer, *args):
    raw = Path(out_dir) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    context = browser.new_context(**device, record_video_dir=str(raw / "tmp"), record_video_size=device["viewport"])
    context.add_init_script(f"window.__promoPointer = {json.dumps(pointer)};")
    context.add_init_script(path=str(OVERLAY))
    page = context.new_page()
    d = Director(page)
    take(d, *args)
    video = page.video
    context.close()
    dst = raw / f"{name}.webm"
    shutil.move(video.path(), dst)
    print(f"録画しました: {dst} {d.marks} 説明文{len(d.captions)}個")
    return {"file": str(dst), "device": "pc" if device is PC else "phone", "marks": d.marks, "captions": d.captions}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="アプリに投稿する作業動画")
    parser.add_argument("--out", required=True, help="出力フォルダ")
    parser.add_argument("--chromium", default=find_chromium(), help="録画に使うChromium")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    base, replay, server = start_server(out / "app")
    tag_ids = tag_ids_by_name(base)
    replay.delay = 2.5  # 処理の進み具合が見えるように

    from playwright.sync_api import sync_playwright
    manifest = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chromium,
                                    args=["--autoplay-policy=no-user-gesture-required"])
        manifest["post"] = record(take_post, "post", browser, out, PHONE, "finger", base, args.video)
        manifest["watch"] = record(take_watch, "watch", browser, out, PHONE, "finger", base,
                                    video_id_by_title(base, VIDEO_TITLE))
        manifest["find"] = record(take_find, "find", browser, out, PHONE, "finger", base)
        manifest["tags"] = record(take_tags, "tags", browser, out, PC, "arrow", base, tag_ids)
        manifest["search"] = record(take_search, "search", browser, out, PHONE, "finger", base)
        browser.close()
    server.should_exit = True
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"manifest: {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
