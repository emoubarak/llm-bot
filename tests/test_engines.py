"""Chat, images and audio input each on their own configurable engine."""
import base64
import json

import httpx
import pytest

from llmbot import openrouter
from llmbot.config import Settings
from llmbot.openrouter import OpenRouter, OpenRouterError

ENV = {"SIGNAL_SERVICE": "s", "PHONE_NUMBER": "p"}


def settings(**env) -> Settings:
    return Settings.from_env({**ENV, **env})


def mock(llm: OpenRouter, job: str, handler) -> None:
    client, url = llm._media[job]
    llm._media[job] = (httpx.AsyncClient(base_url=url, transport=httpx.MockTransport(handler)), url)


def test_an_openrouter_key_alone_still_means_openrouter():
    s = settings(OPENROUTER_API_KEY="k", CHAT_MODEL="m")
    assert s.client_arguments() == {"api_key": "k", "base_url": openrouter.BASE_URL, "local": False}
    assert OpenRouter(**s.client_arguments()).routed


def test_a_custom_endpoint_gets_no_openrouter_fields_or_key():
    s = settings(CHAT_BASE_URL="http://vendor/v1/", CHAT_API_KEY="c", OPENROUTER_API_KEY="k", CHAT_MODEL="m")
    llm = OpenRouter(**s.client_arguments())
    assert not llm.routed and not llm.local
    assert llm._client.headers["authorization"] == "Bearer c"
    assert llm._media["image"][1] == openrouter.BASE_URL


async def test_chat_on_a_custom_endpoint_sends_only_openai_fields():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]})

    client = httpx.AsyncClient(base_url="http://vendor/v1", transport=httpx.MockTransport(handler))
    await OpenRouter("c", base_url="http://vendor/v1", client=client).chat(model="m", messages=[])
    assert set(seen) == {"model", "messages", "temperature", "max_tokens"}


async def test_images_on_another_endpoint_speak_the_openai_api():
    paths = []

    def handler(request):
        paths.append((request.url.path, request.headers["content-type"].split(";")[0]))
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(b"png").decode()}]})

    llm = OpenRouter("", base_url="http://local/v1", local=True, image=("http://img/v1", "i"))
    mock(llm, "image", handler)
    assert (await llm.generate_image(model="x", prompt="a cat")).data == b"png"
    await llm.generate_image(model="x", prompt="a hat", references=[(b"png", "image/png")])
    assert paths == [("/v1/images/generations", "application/json"), ("/v1/images/edits", "multipart/form-data")]


async def test_a_local_chat_with_nothing_for_images_says_what_to_set():
    llm = OpenRouter("", base_url="http://local/v1", local=True)
    with pytest.raises(OpenRouterError, match="IMAGE_BASE_URL"):
        await llm.generate_image(model="x", prompt="a cat")
