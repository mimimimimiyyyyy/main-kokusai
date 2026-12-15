"""
作業の種類の分類のテスト。言葉の照合だけでは作業の種類が付かない動画（作業名が話されない、
タグ一覧に無い作業など）も、AIが作業の種類の一覧から選ぶことで、作業の種類からたどって見つかるようにする。
"""
import json
import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from conftest import FakeLLM, FakeWhisperModel, whisper_segment

ELECTRIC_SPEECH = [whisper_segment(0.0, 3.6, [("このブレーカーの", 0.0, 1.0), ("端子台に", 1.0, 1.8),
                                              ("電線の", 1.8, 2.4), ("結束してね。", 2.4, 3.6)])]
ELECTRIC_PROCEDURE = {"steps": [{"title": "ブレーカー端子台への電線結束", "description": "端子台に電線を結束します。",
                                 "start_segment": 0, "end_segment": 0, "materials": ["電線"],
                                 "cautions": ["感電に注意すること"], "tips": ["しっかりと結束するのがコツ"]}]}


@pytest.fixture
def api(skill, conn, tmp_path):
    app = FastAPI()
    llm = FakeLLM(procedure=[ELECTRIC_PROCEDURE], tag_terms=[{"steps": [{"step_index": 0, "terms": []}]}],
                  work_type=[{"work_type": "配線接続", "new_work_type": ""}])
    ctx = skill.register_skill_transfer(app, conn=conn, whisper_model=FakeWhisperModel(ELECTRIC_SPEECH), llm_fn=llm,
                                        media_dir=str(tmp_path / "media"), run_in_background=False)
    return TestClient(app), ctx, llm


def upload(client, video, title="電気"):
    with open(video, "rb") as f:
        return client.post("/skill/api/videos", data={"title": title}, files={"file": ("a.mp4", f)}).json()["video_id"]


def tag_id(client, name):
    return next(t["tag_id"] for t in client.get("/skill/api/tags").json()["tags"] if t["name"] == name)


def test_seed_has_electrical_work_types(skill, seeded_conn):
    tags = {t["name"]: t for t in skill.list_skill_tags(seeded_conn)}
    assert tags["配線接続"]["parent_id"] == tags["電気工事"]["tag_id"]
    assert tags["電気工事"]["parent_id"] == tags["設備工事"]["tag_id"]
    assert skill.work_type_paths(list(tags.values()))["配線接続"] == "設備工事 > 電気工事 > 配線接続"
    assert skill.match_tag("感電", list(tags.values()))["tag"]["name"] == "感電防止"


def test_video_is_found_from_work_type_even_without_work_words(api, sample_video):
    """作業名が話されない動画でも、AIが選んだ作業の種類で、上位の分類からたどって見つかる。"""
    client, ctx, llm = api
    video_id = upload(client, sample_video)
    video = client.get(f"/skill/api/videos/{video_id}").json()
    assert video["status"] == "done"
    assert "配線接続" in [t["name"] for t in video["video_tags"]]
    for work in ("設備工事", "電気工事", "配線接続"):
        assert [v["video_id"] for v in client.get(f"/skill/api/videos?work_tag={tag_id(client, work)}").json()["videos"]] == [video_id]
    assert client.get("/skill/api/videos?unclassified=true").json()["videos"] == []
    # AIには作業の種類の一覧を「上位 > 下位」の形で渡す
    prompt = llm.prompts_for("work_type")[0]
    assert "- 設備工事 > 電気工事 > 配線接続" in prompt and "このブレーカーの端子台に電線の結束してね。" in prompt


def test_work_type_not_in_list_becomes_candidate_and_unclassified(api, sample_video):
    client, ctx, llm = api
    llm.responses["work_type"] = [{"work_type": "", "new_work_type": "太陽光パネル設置"}]
    video_id = upload(client, sample_video)
    assert [v["video_id"] for v in client.get("/skill/api/videos?unclassified=true").json()["videos"]] == [video_id]
    candidates = client.get("/skill/api/tag_candidates").json()["candidates"]
    assert ("太陽光パネル設置", "作業") in [(c["word"], c["category"]) for c in candidates]


def test_invalid_work_type_is_retried(api, sample_video):
    client, ctx, llm = api
    llm.responses["work_type"] = [{"work_type": "宇宙工事"}, {"work_type": "配線接続"}]
    video_id = upload(client, sample_video)
    assert "配線接続" in [t["name"] for t in client.get(f"/skill/api/videos/{video_id}").json()["video_tags"]]
    assert "一覧の名前から選んでください" in llm.prompts_for("work_type")[1]


def test_reclassify_puts_unclassified_videos_into_work_types(api, sample_video):
    client, ctx, llm = api
    llm.responses["work_type"] = [{"work_type": "", "new_work_type": ""}]
    video_id = upload(client, sample_video)
    assert len(client.get("/skill/api/videos?unclassified=true").json()["videos"]) == 1
    llm.responses["work_type"] = [{"work_type": "配線接続", "new_work_type": ""}]
    assert client.post("/skill/api/reclassify").json() == {"status": "done", "videos": 1}
    assert client.get("/skill/api/videos?unclassified=true").json()["videos"] == []
    assert [v["video_id"] for v in client.get(f"/skill/api/videos?work_tag={tag_id(client, '電気工事')}").json()["videos"]] == [video_id]


def test_rematch_keeps_work_type_without_calling_llm(api, sample_video):
    client, ctx, llm = api
    video_id = upload(client, sample_video)
    n = len(llm.prompts)
    client.post("/skill/api/rematch")
    assert len(llm.prompts) == n
    assert "配線接続" in [t["name"] for t in client.get(f"/skill/api/videos/{video_id}").json()["video_tags"]]


def test_new_seed_rows_are_added_to_existing_db_without_overwriting(skill, tmp_path):
    """以前の初期データで作ったDBにも、増えたタグ（電気工事など）だけが足される。編集した内容は残る。"""
    path = tmp_path / "old.db"
    old = sqlite3.connect(str(path))
    skill.init_skill_db(old)
    old.execute("INSERT INTO skill_tags (name, category, aliases) VALUES ('インパクトドライバー', '道具', ?)",
                (json.dumps(["インパクト", "インパクトレンチ"], ensure_ascii=False),))
    old.commit()
    old.close()
    app = FastAPI()
    ctx = skill.register_skill_transfer(app, conn=sqlite3.connect(str(path), check_same_thread=False),
                                        llm_fn=FakeLLM(), media_dir=str(tmp_path / "m"))
    tags = {t["name"]: t for t in skill.list_skill_tags(ctx.conn)}
    assert "配線接続" in tags and "型枠組立" in tags
    assert tags["インパクトドライバー"]["aliases"] == ["インパクト", "インパクトレンチ"]
