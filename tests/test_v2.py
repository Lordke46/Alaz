from types import SimpleNamespace
import json
from urllib.parse import urlencode

import pytest
import torch

from alaz import CharacterLanguageModel, CharacterTokenizer, count_parameters, learning_rate, preset_config
from chat import cut_response, filter_input, format_prompt, respond
from tools.prepare_trwiki import ALLOWED_CHARS, HAND_DIALOGUES, article_qa, mix_dialogues
from tools import prepare_trwiki


@pytest.mark.parametrize("preset, expected", [("1m", 1_035_936), ("10m", 10_784_256)])
def test_preset_parameter_count_matches_real_model(preset, expected):
    config = preset_config(100, preset)
    model = CharacterLanguageModel(config)
    assert sum(p.numel() for p in model.parameters()) == count_parameters(config) == expected
    assert config.block_size == (128 if preset == "1m" else 256)
    assert preset_config(100, preset, n_layer=1).n_layer == 1


def test_warmup_and_cosine_boundaries_and_order():
    values = [learning_rate(step, 100, 10, 0.001) for step in range(1, 101)]
    assert values[0] == pytest.approx(0.0001)
    assert values[9] == pytest.approx(0.001)
    assert values[-1] == pytest.approx(0.0001)
    assert values[:10] == sorted(values[:10])
    assert values[10:] == sorted(values[10:], reverse=True)
    assert learning_rate(3, 3, 200, 0.001) == pytest.approx(0.0001)
    assert learning_rate(1, 1, 0, 0.001) == pytest.approx(0.0001)


def test_chat_format_retains_complete_turns_and_truncates_long_user():
    history = [("Selam", "Merhaba!"), ("Nasılsın?", "İyiyim.")]
    prompt = format_prompt(history, "İstanbul nedir?", 256)
    assert prompt.startswith("Kullanıcı: Selam\nAlaz: Merhaba!\n\n")
    assert prompt.endswith("Kullanıcı: İstanbul nedir?\nAlaz: ")
    short = format_prompt(history, "a" * 300, 64)
    assert len(short) == 64 and short.startswith("Kullanıcı: ") and short.endswith("\nAlaz: ")


@pytest.mark.parametrize("text, expected", [
    ("Bir yanıt.\nKullanıcı: yeni soru", "Bir yanıt."),
    ("Bir yanıt.\n\nDevam", "Bir yanıt."),
    ("Bir\nKullanıcı:\n\n", "Bir"),
])
def test_chat_stop_markers(text, expected):
    assert cut_response(text) == (expected, True)
    assert cut_response("normal\nsatır") == ("normal\nsatır", False)


def test_chat_unknown_unicode_is_dropped_and_reported():
    tokenizer = CharacterTokenizer.from_text("Merhaba çğıİöşü")
    cleaned, unknown = filter_input("Merhaba🙂中", tokenizer)
    assert cleaned == "Merhaba" and set(unknown) == {"🙂", "中"}


def test_chat_generation_stops_immediately_at_next_user():
    text = "Yanıt.\nKullanıcı: Bu üretilmemeli"
    tokenizer = CharacterTokenizer.from_text(text + "Alaz: Soru?")

    class ScriptedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(block_size=256)
            self.calls = 0

        def generate(self, ids, count, temperature, top_k):
            token = tokenizer.stoi[text[self.calls]]
            self.calls += 1
            return torch.cat((ids, torch.tensor([[token]])), dim=1)

    model = ScriptedModel()
    assert respond(model, tokenizer, "Kullanıcı: Soru?\nAlaz: ") == "Yanıt."
    assert model.calls == len("Yanıt.\nKullanıcı:")


def test_qa_uses_only_two_lead_sentences_and_person_template():
    page = {"title": "Örnek Kişi", "categories": [{"title": "Kategori:1900 doğumlular"}]}
    qa = article_qa(page, ["Örnek Kişi bir yazardır. Türkçe eserler yazmıştır. Üçüncü cümle alınmaz."])
    assert qa[0] == "Kullanıcı: Örnek Kişi kimdir?\nAlaz: Örnek Kişi bir yazardır. Türkçe eserler yazmıştır.\n\n"
    assert len(qa) == 3 and "hakkında bilgi verir misin?" in qa[-1]
    assert len(article_qa({"title": "İstanbul"}, ["İstanbul bir şehirdir."])) == 2
    assert article_qa({"title": "中"}, ["Bir açıklama."]) == []
    assert article_qa(page, []) == []


def test_dialogue_mix_ratio_allowed_vocab_and_reproducibility():
    prose = [f"Türkçe paragraf {i}. " * 30 for i in range(100)]
    qa = [f"Kullanıcı: Konu {i} nedir?\nAlaz: Konu {i} bir örnektir.\n\n" for i in range(1000)]
    text, summary = mix_dialogues(prose, qa)
    assert 0.25 <= summary["dialogue_ratio"] <= 0.30
    assert len(HAND_DIALOGUES) == 30 and set(text) <= ALLOWED_CHARS
    assert (text, summary) == mix_dialogues(prose, qa)
    assert all(paragraph + "\n\n" in text for paragraph in prose)


def test_append_reuses_cached_articles_and_skips_duplicates_offline(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    cached = tmp_path / "cached"
    cached.mkdir()
    raw = tmp_path / "new-raw"
    raw.mkdir()

    def page(number):
        title = f"Örnek {number}"
        paragraph = f"{title} için açıklama " + "Türkçe bilgi ve örnek metin " * 140 + "."
        return {"pageid": number, "title": title, "lastrevid": number + 1000,
                "revisions": [{"slots": {"main": {"content": paragraph}}}]}

    old = [page(i) for i in range(100)]
    paragraphs = [prepare_trwiki.page_wikitext(item) for item in old]
    (repo / "data.txt").write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")
    (cached / "api-00001.raw.json").write_text(json.dumps({"query": {"pages": old}}), encoding="utf-8")
    sources = "\n".join("https://tr.wikipedia.org/w/index.php?" + urlencode({"title": p["title"], "oldid": p["lastrevid"]}) for p in old)
    (repo / "DATA_SOURCES.md").write_text(sources, encoding="utf-8")

    class FakeApi:
        def __init__(self, raw_dir, delay):
            self.request_count = self.success_count = 0

        def get_json(self, params):
            self.request_count += 1
            self.success_count += 1
            # Aynı kimlik ve farklı kimlikle aynı başlık da yeniden alınmamalı.
            duplicate_title = page(9999) | {"title": old[0]["title"]}
            return {"query": {"pages": old + [duplicate_title] + [page(i) for i in range(100, 500)]}}

    monkeypatch.setattr(prepare_trwiki, "WikimediaApi", FakeApi)
    stats = prepare_trwiki.extend_corpus(output_path=repo / "data.txt", raw_dir=raw,
        target_mb=2, delay=1, max_requests=1, repo_root=repo, existing_raw_dir=cached)
    result = (repo / "data.txt").read_text(encoding="utf-8")
    assert stats["existing_articles"] == 100 and stats["api_requests"] == 1
    assert 1_960_000 <= stats["bytes"] <= 2_000_000
    assert 0.25 <= stats["dialogue_ratio"] <= 0.30
    assert all(result.count(paragraph + "\n\n") == 1 for paragraph in paragraphs)
    assert "CC BY-SA 4.0" in (repo / "DATA_SOURCES.md").read_text(encoding="utf-8")
