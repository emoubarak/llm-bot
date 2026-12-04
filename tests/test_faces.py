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
    assert len(call["references"]) == 1 and call["prompt"].startswith("Reference image 1 is the face of lea.")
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
    assert tool_out.startswith("Nobody called Noa is known")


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


NOA = ("+33666666666", "66666666-6666-6666-6666-666666666666", "Noa")


def _to_group(h: Harness, before: int) -> list:
    return [m for m in h.sent()[before:] if m.recipients == [ChatTestCase.group_id]]


async def test_the_image_goes_to_the_group_even_when_the_model_does_not_send_it(owned: Harness):
    """The local model never called send_to_group (0 in 8, 2026-12-04): code routes the image."""
    await _save_lea(owned)
    owned.llm.script = [{"name": "generate_image", "arguments": {"prompt": "x", "people": ["Lea"], "top_text": "a"}},
                        "voilà"]
    before = len(owned.sent())
    await owned.run(group_message(PAUL, "fais un meme de Lea", private=True))
    group = _to_group(owned, before)
    assert len(group) == 1 and group[0].base64_attachments
    assert owned.sent()[-1].message == "voilà" and not owned.sent()[-1].base64_attachments


async def test_show_me_first_keeps_it_here_then_send_it_posts_the_same_image(owned: Harness):
    await _save_lea(owned)
    owned.llm.script = [{"name": "generate_image", "arguments": {"prompt": "x", "people": ["Lea"]}}, "la voilà"]
    before = len(owned.sent())
    await owned.run(group_message(PAUL, "fais un meme de Lea, montre-le moi d'abord", private=True))
    assert _to_group(owned, before) == [] and owned.sent()[-1].base64_attachments
    owned.llm.script = [{"name": "send_to_group", "arguments": {}}, "envoyé"]
    before = len(owned.sent())
    await owned.run(group_message(PAUL, "parfait envoie-le dans le groupe", private=True))
    assert len(_to_group(owned, before)) == 1 and len(owned.llm.image_calls) == 1


async def test_make_meme_is_sent_back_to_generate_image_for_someone_with_a_photo(owned: Harness):
    await _save_lea(owned)
    owned.llm.script = [{"name": "make_meme", "arguments": {"template": "doge", "lines": ["a", "b"]}}, "ok"]
    await owned.run(group_message(PAUL, "fais un meme de lea qui dit bonjour", private=True))
    out = [m for m in owned.llm.chat_calls[-1]["messages"] if m["role"] == "tool"][-1]["content"]
    assert out.startswith("Not with make_meme: Lea has a saved photo")


async def test_a_failed_image_posts_nothing_in_the_group(owned: Harness):
    owned.llm.script = [{"name": "generate_image", "arguments": {"prompt": "x", "people": ["Noa"]}},
                        {"name": "send_to_group", "arguments": {"message": "regardez"}}, "ok"]
    before = len(owned.sent())
    await owned.run(group_message(PAUL, "meme de Noa pour le groupe", private=True))
    assert _to_group(owned, before) == []


async def test_a_photo_saved_by_name_is_found_once_the_person_writes(owned: Harness):
    owned.llm.script = [{"name": "remember_face", "arguments": {"person": "Noa", "image": "img1"}}, "ok"]
    await owned.run(group_message(PAUL, "voilà Noa", private=True, attachments=[image_attachment()]))
    await owned.run(group_message(NOA, "salut"))
    owned.llm.script = [{"name": "generate_image", "arguments": {"prompt": "x", "people": ["Noa"]}}, "ok"]
    await owned.run(group_message(PAUL, "image de Noa", private=True))
    assert len(owned.llm.image_calls[-1]["references"]) == 1
    owned.llm.script = [{"name": "remember_face", "arguments": {"person": "Noa", "forget": True}}, "ok"]
    await owned.run(group_message(PAUL, "oublie la photo de Noa", private=True))
    assert owned.store.faces() == {}


async def test_an_ambiguous_name_is_asked_not_saved(owned: Harness):
    await owned.run(group_message(("+33688888888", "88888888-8888-8888-8888-888888888888", "Noah"), "yo"))
    await owned.run(group_message(("+33677777777", "77777777-7777-7777-7777-777777777777", "Noam"), "yo"))
    owned.llm.script = [{"name": "remember_face", "arguments": {"person": "Noa", "image": "img1"}}, "?"]
    await owned.run(group_message(PAUL, "voilà Noa", private=True, attachments=[image_attachment()]))
    assert owned.store.faces() == {}


async def test_a_long_caption_is_refused_before_paying(owned: Harness):
    owned.llm.script = [{"name": "generate_image", "arguments": {"prompt": "x", "top_text": "mot " * 30}}, "ok"]
    await owned.run(group_message(PAUL, "image", private=True))
    assert owned.llm.image_calls == []


def test_emoji_are_left_out_of_the_caption():
    assert faces.clean_caption("quand le gratin 😂🔥 est froid’ «ok» é") == "quand le gratin est froid’ «ok» é"


async def test_a_character_is_found_by_an_other_name_and_does_not_pick_the_group(owned: Harness, tmp_path):
    path = faces.save_face(tmp_path, "name:le voisin", b"x", "image/png")
    from tests.conftest import PNG_1PX
    path.write_bytes(PNG_1PX)
    owned.store.set_face("name:le voisin", "Le Voisin", str(path), "image/png", "voisin, le gars d'en face")
    owned.llm.script = [{"name": "generate_image", "arguments": {"prompt": "x", "people": ["le gars d'en face"]}}, "ok"]
    await owned.run(group_message(PAUL, "meme du gars d'en face", private=True))
    assert len(owned.llm.image_calls[-1]["references"]) == 1
    assert "Le Voisin (also called voisin, le gars d'en face)" in owned.llm.last_system()


async def test_only_the_people_the_request_names_get_a_face_labelled_as_asked(owned: Harness, tmp_path):
    """Asked for "Badr" and someone unknown, the local model added the owner's face (2026-12-04)."""
    await _save_lea(owned)
    from dataclasses import replace
    owned.handler.agent.settings = replace(owned.handler.agent.settings, people="Lea = Lili")
    path = faces.save_face(tmp_path, PAUL[1], b"x", "image/png")
    from tests.conftest import PNG_1PX
    path.write_bytes(PNG_1PX)
    owned.store.set_face(PAUL[1], "Paul", str(path), "image/png")
    await owned.run(group_message(PAUL, "salut", ))
    owned.llm.script = [{"name": "generate_image", "arguments": {"prompt": "x", "people": ["Lili", "Paul"]}}, "ok"]
    await owned.run(group_message(PAUL, "fais un meme de lili en dauphin", private=True))
    outs = [m["content"] for m in owned.llm.chat_calls[-1]["messages"] if m["role"] == "tool"]
    assert outs[0].endswith("(Paul got no face: not named in the request.)")
    call = owned.llm.image_calls[-1]
    assert len(call["references"]) == 1 and call["prompt"].startswith("Reference image 1 is the face of Lili (Lea).")


async def test_an_unknown_name_is_asked_about_not_replaced(owned: Harness):
    owned.llm.script = [{"name": "generate_image", "arguments": {"prompt": "x", "people": ["Zorglub"]}}, "c'est qui ?"]
    await owned.run(group_message(PAUL, "meme de zorglub en dauphin", private=True))
    out = [m for m in owned.llm.chat_calls[-1]["messages"] if m["role"] == "tool"][-1]["content"]
    assert out.startswith("Nobody called Zorglub is known") and owned.llm.image_calls == []


async def test_an_unknown_name_ends_on_the_question_whatever_the_model_says(owned: Harness):
    owned.llm.script = [{"name": "generate_image", "arguments": {"prompt": "x", "people": ["Zorglub"]}},
                        {"name": "generate_image", "arguments": {"prompt": "x"}}, "le délire est servi"]
    await owned.run(group_message(PAUL, "génère un meme de zorglub en dauphin", private=True))
    assert owned.llm.image_calls == []
    assert owned.sent()[-1].message.startswith("Who is Zorglub?")


async def test_an_image_asked_and_not_made_is_sent_back_once(owned: Harness):
    owned.llm.script = ["c'est fait frr", {"name": "generate_image", "arguments": {"prompt": "un chat"}}, "voilà"]
    await owned.run(group_message(PAUL, "génère un meme de chat", private=True))
    assert len(owned.llm.image_calls) == 1


async def test_a_typo_in_a_name_still_gets_the_face(owned: Harness, tmp_path):
    from tests.conftest import PNG_1PX
    path = faces.save_face(tmp_path, "name:badreddine", b"x", "image/png")
    path.write_bytes(PNG_1PX)
    owned.store.set_face("name:badreddine", "Badreddine", str(path), "image/png")
    owned.llm.script = [{"name": "generate_image", "arguments": {"prompt": "x"}}, "ok"]   # the model names nobody
    await owned.run(group_message(PAUL, "génère un meme de badredinne qui mange une sandale", private=True))
    call = owned.llm.image_calls[-1]
    assert len(call["references"]) == 1 and call["prompt"].startswith("Reference image 1 is the face of Badreddine.")


async def test_a_character_named_like_the_start_of_a_member_is_the_character(owned: Harness, tmp_path):
    from tests.conftest import PNG_1PX
    await owned.run(group_message(("+33699999999", "99999999-9999-9999-9999-999999999999", "Julien"), "yo"))
    path = faces.save_face(tmp_path, "name:jul", b"x", "image/png")
    path.write_bytes(PNG_1PX)
    owned.store.set_face("name:jul", "Jul", str(path), "image/png")
    assert owned.handler.agent._resolve("jul")[0] == "name:jul"


async def test_words_of_the_caption_do_not_keep_the_meme_in_private(owned: Harness):
    await _save_lea(owned)
    owned.llm.script = [{"name": "generate_image", "arguments": {"prompt": "x", "people": ["Lea"]}}, "ok"]
    before = len(owned.sent())
    await owned.run(group_message(PAUL, "fais un meme de Lea qui dit viens ici à moi d'abord", private=True))
    assert len(_to_group(owned, before)) == 1


async def test_which_group_answered_by_its_name_posts_the_image_shown(owned: Harness, mocker, tmp_path):
    from llmbot.handler import LLMHandler
    from tests.conftest import GROUP_INTERNAL, PNG_1PX
    mocker.patch.object(LLMHandler, "_owner_groups", lambda self, c: {"Famille": GROUP_INTERNAL, "Boulot": "b3RoZXI="})
    path = faces.save_face(tmp_path, "name:jul", b"x", "image/png")
    path.write_bytes(PNG_1PX)
    owned.store.set_face("name:jul", "Jul", str(path), "image/png")
    owned.llm.script = [{"name": "generate_image", "arguments": {"prompt": "x", "people": ["Jul"]}}, "voilà"]
    await owned.run(group_message(PAUL, "fais un meme de Jul", private=True))
    assert owned.sent()[-1].message.endswith("Which group should I post it in? Famille, Boulot")
    owned.llm.script = ["ok je l'envoie"]
    before = len(owned.sent())
    await owned.run(group_message(PAUL, "famille", private=True))
    group = _to_group(owned, before)
    assert len(group) == 1 and group[0].base64_attachments and len(owned.llm.image_calls) == 1
