"""Reply checks for tickets #19-#22, on the cases seen in the group."""
from llmbot import checks


def test_language():
    assert checks.language("What are you saying bruh") == "en"
    assert checks.language("mdr je dis que le tweet parle de sécurité alimentaire") == "fr"
    assert checks.language("Attardé li weldek") is None
    assert checks.language("Mop") is None
    assert checks.language("De rien, c'était mon duty") == "fr"
    assert checks.language("traduis en anglais : je suis là") is None


def test_wrong_addressee():
    others = {"Youssef": {"Youssef"}, "Sam Gel": {"Sam Gel", "Simo", "Samgel"}}
    me = {"Mehdiurge", "Mehdi"}
    assert checks.wrong_addressee("sinon oui, Mop caca, t'es trop fort Youssef t'as dû me voir", me, others,
                                  "Mop caca 💩") == "Youssef"
    # speaking about someone is fine
    assert checks.wrong_addressee("tu te retrouves dans le caca de Youssef avec le chef de loge", me, others, "x") is None
    assert checks.wrong_addressee("Tu voulais dire quoi, que Sam Gel a enfin trouvé", me, others, "x") is None
    assert checks.wrong_addressee("Younes, lui, il regarde", me, others, "x") is None
    assert checks.wrong_addressee("Youssef, t'es le pire", me, others, "Mop roast tout le monde") is None
    # the request names them: talking to them is what was asked
    assert checks.wrong_addressee("Simo t'es grillé", me, others, "Mop dis à Simo qu'il est grillé") is None


def test_recycled_skips_names_fillers_and_what_is_asked():
    own = ["mdr le caca de Youssef c'est le seul endroit", "Wsh Sam Gel, première règle"]
    names = {"Youssef", "Sam Gel"}
    assert checks.recycled("le compas, c'est le caca de Youssef en version loge", own, "Mop le t-shirt franc-maçon",
                           names) == ["caca youssef"]
    assert checks.recycled("Wsh Sam Gel, le climat", own, "Mop le climat", names) == []      # a name and a filler
    assert checks.recycled("le caca de Youssef encore", own, "Mop parle du caca de Youssef", names) == []  # asked


def test_length_rules():
    assert checks.limit_request("Mop stp limite toi a deux phrases par message") == (2, True)
    assert checks.limit_request("Mop en 4 ligne max stp") == (4, False)
    assert checks.limit_request("Mop tes réponses doivent être courtes") == (3, True)
    assert checks.limit_request("Mop tu peux faire des longues réponses") == (0, True)
    assert checks.limit_request("Mop raconte une blague") == (None, False)
    assert checks.limit_request("Mop 10 blagues, une ligne max chacune") == (None, False)
    assert checks.limit_request("Mop c'est bien une phrase de Youssef ça ?") == (None, False)
    assert checks.limit_request("Mop dis moi en une phrase pourquoi tu dis toujours ça") == (1, False)
    assert checks.limit_request("Mop oublie la limite") == (0, True)
    assert checks.limit_request("Mop réponse courte") == (None, False)
    assert checks.cut_to_sentences("Un. Deux ! Trois ? Quatre.", 2) == "Un. Deux !"
    assert checks.cut_to_sentences("- a\n- b\n- c", 2) == "- a\n- b"
    assert checks.cut_to_sentences("Lis lemonde.fr/x. Le BTC vaut 97.500, soit +3.2 %. Fin.", 2) == \
        "Lis lemonde.fr/x. Le BTC vaut 97.500, soit +3.2 %."
    assert checks.cut_to_sentences("1. Youssef\n2. Sam\n3. OT", 2) == "1. Youssef\n2. Sam"


# ── in the bot ───────────────────────────────────────────────────────────────

from llmbot.agent import FIX_NOTE  # noqa: E402
from tests.conftest import LEA, PAUL, Harness, group_message  # noqa: E402


async def test_a_length_rule_holds_for_the_chat_until_lifted(harness: Harness):
    await harness.run(group_message(PAUL, "jarvis limite toi à deux phrases par message"))
    harness.llm.script = ["Un. Deux. Trois. Quatre."]
    await harness.run(group_message(LEA, "jarvis raconte ta journée"))
    assert harness.sent_texts()[-1] == "Un. Deux."
    assert "at most 2 sentences" in harness.llm.last_user_text()
    await harness.run(group_message(PAUL, "jarvis tu peux faire des longues réponses maintenant"))
    harness.llm.script = ["Un. Deux. Trois."]
    await harness.run(group_message(LEA, "jarvis raconte ta journée"))
    assert harness.sent_texts()[-1] == "Un. Deux. Trois."


async def test_english_answered_in_french_is_sent_back_once(harness: Harness):
    harness.llm.script = ["je dis que le tweet est nul et que tu es lent", "I'm saying the tweet is bad."]
    await harness.run(group_message(PAUL, "jarvis what are you saying bruh"))
    assert harness.sent_texts() == ["I'm saying the tweet is bad."]
    assert "in English" in harness.llm.chat_calls[-1]["messages"][-1]["content"]
