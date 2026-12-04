"""A photo per person, and a meme asked in private posted in the group (owner, 2026-12-04): "fais un meme de X qui
dit …" in private, the bot uses X's saved photo for the face and posts the meme in the group, so the group does not
see it coming."""
from __future__ import annotations

import io

import pytest
from signalbot.test_utils import ChatTestCase

from llmbot import faces
from llmbot.media import cleanup_attachments
from tests.conftest import CHAT_ID, LEA, PAUL, Harness, group_message, image_attachment


@pytest.fixture
def owned(mocker, tmp_path):
    return Harness(mocker, tmp_path, owner_number=PAUL[0])


def _tools(harness: Harness) -> list[str]:
    return [t["function"]["name"] for t in harness.llm.chat_calls[-1]["tools"] or []]


async def _save_lea(h: Harness) -> None:
    await h.run(group_message(LEA, "salut tout le monde"))
    h.llm.script = [{"name": "remember_face", "arguments": {"person": "Lea", "image": "img1"}}, "c'est noté"]
    await h.run(group_message(PAUL, "voilà Lea", private=True, attachments=[image_attachment()]))


async def test_the_owner_saves_a_photo_and_it_outlives_the_attachments(owned: Harness, tmp_path):
    await _save_lea(owned)
    rows = owned.store.faces()
    assert list(rows) == [LEA[1]] and rows[LEA[1]]["name"] == "Lea"
    path = rows[LEA[1]]["path"]
    assert path.startswith(str(tmp_path / "people"))
    cleanup_attachments(tmp_path, 0)   # every attachment goes, the face stays
    assert (tmp_path / "people").exists() and __import__("pathlib").Path(path).exists()
    tool_out = [m for m in owned.llm.chat_calls[-1]["messages"] if m["role"] == "tool"][-1]["content"]
    assert tool_out.startswith("Saved")


async def test_someone_else_cannot_save_a_photo(owned: Harness):
    await owned.run(group_message(LEA, "jarvis c'est Paul", attachments=[image_attachment()]))
    assert "remember_face" not in _tools(owned)
    owned.llm.script = [{"name": "remember_face", "arguments": {"person": "Paul", "image": "img1"}}, "non"]
    await owned.run(group_message(LEA, "jarvis garde la photo de Paul", attachments=[image_attachment()]))
    assert owned.store.faces() == {}


async def test_in_private_the_owner_is_told_the_people_of_his_groups(owned: Harness):
    await owned.run(group_message(LEA, "yo"))
    await owned.run(group_message(PAUL, "c'est qui Lea", private=True))
    system = owned.llm.last_system()
    assert "People of the owner's groups" in system and "Lea" in system
    assert "send_to_group" in _tools(owned)


async def test_a_meme_asked_in_private_goes_to_the_group_with_the_face(owned: Harness):
    await _save_lea(owned)
    owned.llm.script = [
        {"name": "generate_image", "arguments": {"prompt": "Lea in a kitchen, shocked", "people": ["lea"],
                                                 "top_text": "quand le gratin", "bottom_text": "est encore froid"}},
        {"name": "send_to_group", "arguments": {}},
        "c'est parti dans le groupe",
    ]
    before = len(owned.sent())
    await owned.run(group_message(PAUL, "fais un meme de Lea qui attend son gratin", private=True))
    call = owned.llm.image_calls[-1]
    assert len(call["references"]) == 1 and call["prompt"].startswith("Reference image 1 is Lea")
    assert "gratin" not in call["prompt"].split(":", 1)[0]
    sent = owned.sent()[before:]
    assert len(sent) == 2
    to_group, to_owner = sent
    assert to_group.recipients == [ChatTestCase.group_id] and to_group.base64_attachments
    assert to_owner.recipients[0] in PAUL[:2] and not to_owner.base64_attachments
    assert to_owner.message == "c'est parti dans le groupe"
    stored = owned.store.recent(CHAT_ID, 5)
    assert stored[-1].author_id == owned.settings.phone_number and stored[-1].images()


async def test_no_photo_means_no_face_and_the_model_is_told(owned: Harness):
    owned.llm.script = [{"name": "generate_image", "arguments": {"prompt": "x", "people": ["Noa"]}}, "pas de photo"]
    await owned.run(group_message(PAUL, "meme de Noa", private=True))
    assert owned.llm.image_calls == []
    tool_out = [m for m in owned.llm.chat_calls[-1]["messages"] if m["role"] == "tool"][-1]["content"]
    assert tool_out.startswith("No photo saved for Noa")


async def test_send_to_group_is_not_offered_in_a_group_nor_to_others(owned: Harness):
    await owned.run(group_message(PAUL, "jarvis yo"))
    assert "send_to_group" not in _tools(owned)
    await owned.run(group_message(LEA, "jarvis yo", private=True))
    assert "send_to_group" not in _tools(owned) and "remember_face" not in _tools(owned)


def test_forget_drops_the_photo(owned: Harness, tmp_path):
    path = faces.save_face(tmp_path, "name:noa", b"x", "image/png")
    owned.store.set_face("name:noa", "Noa", str(path), "image/png")
    assert owned.store.delete_face("name:noa") == str(path)
    assert owned.store.faces() == {}


def test_the_caption_is_drawn_and_fits():
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (512, 512), "gray").save(buf, "PNG")
    data, media = faces.caption(buf.getvalue(), "quand tu ouvres le frigo à 3h du matin",
                                "et qu'il reste rien du tout")
    assert media == "image/jpeg"
    out = Image.open(io.BytesIO(data))
    assert out.size == (512, 512)
    top = out.crop((0, 0, 512, 100)).convert("L").getextrema()
    assert top[0] < 40 and top[1] > 220   # black outline and white letters at the top
