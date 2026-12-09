"""The optional LLM: provider choice, the NVIDIA request, and the fallback to rules.

No test here touches the network: urllib's urlopen is replaced by a fake.
"""
import json
import logging
import urllib.error

import pytest

from src import ai_recommendations as ai

LLM_SETTINGS = ("NVIDIA_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER", "NVIDIA_MODEL",
                "NVIDIA_BASE_URL", "ANTHROPIC_MODEL", "LLM_MODEL")
GOOD_REPLY = json.dumps({"recommendation": "Call the customer and offer a contract.",
                         "suggested_action": "Offer a contract", "expected_objective": "Keep the customer"})


@pytest.fixture(autouse=True)
def no_llm_settings(monkeypatch):
    """Start every test with no key set, even if the developer has one in the shell."""
    for name in LLM_SETTINGS:
        monkeypatch.delenv(name, raising=False)


def make_facts() -> dict:
    return {
        "customer_id": "SECRET-ID-123", "churn_probability": 0.8, "risk_level": "High",
        "monthly_charges": 90.0, "revenue_at_risk": 72.0,
        "profile": {"tenure_months": 3, "contract": "Month-to-month", "internet_service": "Fiber optic",
                    "payment_method": "Electronic check", "has_tech_support": False,
                    "has_online_security": False},
        "drivers_up": [{"feature": "tenure_months", "description": "Tenure of 3 months", "impact": 0.9},
                       {"feature": "contract", "description": "Month-to-month contract", "impact": 0.4}],
        "drivers_down": [],
    }


class FakeResponse:
    def __init__(self, body: bytes):
        self.body = body

    def read(self) -> bytes:
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def fake_nvidia(captured: dict, reply: str = GOOD_REPLY):
    def urlopen(request, timeout=None):
        captured["request"], captured["timeout"] = request, timeout
        return FakeResponse(json.dumps({"choices": [{"message": {"content": reply}}]}).encode("utf-8"))
    return urlopen


# ---------- which provider ----------

def test_no_keys_means_no_provider():
    assert ai.get_provider() is None


def test_the_provider_follows_the_key_that_is_set(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert ai.get_provider() == "anthropic"
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-x")
    assert ai.get_provider() == "nvidia"


def test_nvidia_comes_first_when_both_are_set_and_llm_provider_can_choose(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-x")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert ai.get_provider() == "nvidia"
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    assert ai.get_provider() == "anthropic"


def test_choosing_a_provider_without_its_key_means_no_provider(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    assert ai.get_provider() is None


# ---------- reading the reply ----------

def test_json_is_found_inside_fences_and_surrounding_text():
    expected = {"recommendation": "Call the customer and offer a contract.",
                "suggested_action": "Offer a contract", "expected_objective": "Keep the customer"}
    assert ai.parse_llm_json("```json\n" + GOOD_REPLY + "\n```") == expected
    assert ai.parse_llm_json("Here is the plan:\n" + GOOD_REPLY + "\nHope it helps.") == expected


def test_unusable_replies_are_rejected():
    with pytest.raises(ValueError):
        ai.parse_llm_json("I cannot help with that.")
    with pytest.raises(ValueError):
        ai.parse_llm_json(json.dumps({"recommendation": "x", "suggested_action": "y"}))     # missing key
    with pytest.raises(ValueError):
        ai.parse_llm_json(json.dumps({"recommendation": "x", "suggested_action": 5,
                                      "expected_objective": "z"}))                          # not text


def test_the_customer_id_is_not_sent_to_the_provider():
    sent = ai.facts_for_llm(make_facts())
    assert "customer_id" not in sent and "SECRET-ID-123" not in json.dumps(sent)
    assert sent["drivers_up"] and sent["profile"]["contract"] == "Month-to-month"


# ---------- the NVIDIA call ----------

def test_the_nvidia_request_is_an_openai_style_chat_completion(monkeypatch):
    captured = {}
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test-key")
    monkeypatch.setattr(ai.urllib.request, "urlopen", fake_nvidia(captured))

    rec = ai.generate_recommendation(make_facts())

    request = captured["request"]
    body = json.loads(request.data.decode("utf-8"))
    assert rec["source"] == ai.SOURCE_LLM and rec["suggested_action"] == "Offer a contract"
    assert request.full_url == "https://integrate.api.nvidia.com/v1/chat/completions"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer nvapi-test-key"
    assert body["model"] == ai.NVIDIA_DEFAULT_MODEL and body["max_tokens"] > 0
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert "SECRET-ID-123" not in request.data.decode("utf-8")
    assert captured["timeout"] == ai.LLM_TIMEOUT_SECONDS
    # The prediction part of the record still comes from the model, not from the LLM
    assert rec["churn_probability"] == 0.8 and rec["main_reasons"][0] == "Tenure of 3 months"


def test_the_model_and_the_address_can_be_changed(monkeypatch):
    captured = {}
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-x")
    monkeypatch.setenv("NVIDIA_MODEL", "meta/some-other-model")
    monkeypatch.setenv("NVIDIA_BASE_URL", "https://example.test/v1/")
    monkeypatch.setattr(ai.urllib.request, "urlopen", fake_nvidia(captured))
    ai.generate_recommendation(make_facts())
    assert captured["request"].full_url == "https://example.test/v1/chat/completions"
    assert json.loads(captured["request"].data)["model"] == "meta/some-other-model"


# ---------- falling back to the rules ----------

def test_http_errors_fall_back_to_rules_and_say_why_without_leaking_the_key(monkeypatch, caplog):
    def refuse(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-secret-value")
    monkeypatch.setattr(ai.urllib.request, "urlopen", refuse)
    with caplog.at_level(logging.WARNING):
        rec = ai.generate_recommendation(make_facts())
    assert rec["source"] == ai.SOURCE_RULES and "check-in call" in rec["recommendation"]
    assert "HTTP 401" in caplog.text and "check the API key" in caplog.text
    assert "nvapi-secret-value" not in caplog.text


def test_common_http_errors_come_with_a_hint():
    def error(code):
        return ai._describe_error(urllib.error.HTTPError("u", code, "x", {}, None))
    assert "model name" in error(404) and "rate limit" in error(429)
    assert error(500) == "HTTP 500"
    assert ai._describe_error(TimeoutError()) == "TimeoutError"


def test_a_garbled_reply_falls_back_to_rules(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-x")
    monkeypatch.setattr(ai.urllib.request, "urlopen", fake_nvidia({}, reply="Sorry, I cannot do that."))
    assert ai.generate_recommendation(make_facts())["source"] == ai.SOURCE_RULES


def test_an_address_that_is_not_https_is_refused_and_nothing_is_sent(monkeypatch):
    def must_not_be_called(request, timeout=None):
        raise AssertionError("no request should be made")

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-x")
    monkeypatch.setenv("NVIDIA_BASE_URL", "http://insecure.example/v1")
    monkeypatch.setattr(ai.urllib.request, "urlopen", must_not_be_called)
    assert ai.generate_recommendation(make_facts())["source"] == ai.SOURCE_RULES


def test_use_llm_false_never_touches_the_network(monkeypatch):
    def must_not_be_called(request, timeout=None):
        raise AssertionError("no request should be made")

    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-x")
    monkeypatch.setattr(ai.urllib.request, "urlopen", must_not_be_called)
    assert ai.generate_recommendation(make_facts(), use_llm=False)["source"] == ai.SOURCE_RULES