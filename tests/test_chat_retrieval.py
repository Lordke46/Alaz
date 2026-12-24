from types import SimpleNamespace

import pytest
import torch

from alaz import CharacterTokenizer
from chat import case_variants, cut_response, extract_topic, respond, retrieve_answer
from retrieval import RetrievalIndex, first_sentences, fold, load_or_build, parse_corpus

CORPUS = (
    "Kullanıcı: İstanbul nedir?\nAlaz: İstanbul, Türkiye'nin en kalabalık şehridir. "
    "Marmara kıyısında yer alır. Üçüncü cümle. Dördüncü cümle.\n\n"
    "Kullanıcı: Irak hakkında bilgi verir misin?\nAlaz: Irak, Batı Asya'da bir ülkedir.\n\n"
    "Kullanıcı: Wolfgang Amadeus Mozart kimdir?\nAlaz: Mozart, Avusturyalı bir besteciydi.\n\n"
    "Kullanıcı: Aleksandr Nevskiy (film) nedir?\nAlaz: Sovyet yapımı bir filmdir.\n\n"
    "Kullanıcı: Ankara Demirspor (kadın voleybol takımı) nedir?\nAlaz: Bir voleybol takımıdır.\n\n"
    "Kullanıcı: Bugün hava nasıl?\nAlaz: Bilmiyorum.\n\n"
    "Maitake (mantar), Grifola frondosa adlı polipor mantarıdır. Yaz sonunda bulunur ve yenir.\n\n"
    "Bu nedenle başka bir konuda uzun bir düzyazı paragrafı burada yer alır ve başlığı yoktur.\n\n"
)


@pytest.fixture(scope="module")
def index():
    return RetrievalIndex(parse_corpus(CORPUS))


@pytest.mark.parametrize("text, expected", [
    ("Bir yanıt.\nKullanıcı: yeni soru", ("Bir yanıt.", True)),
    ("Bir yanıt.\n\nDevam", ("Bir yanıt.", True)),
    ("Bir yanıt.\nAlaz: ikinci", ("Bir yanıt.", True)),
    ("normal\nsatır", ("normal\nsatır", False)),
])
def test_cut_response_markers(text, expected):
    assert cut_response(text) == expected


def test_cut_response_drops_repeated_question_and_keeps_next_answer():
    text = "Mozart kimdir?\nAlaz: Mozart bir bestecidir.\nAlaz: üçüncü"
    assert cut_response(text, "Mozart kimdir?") == ("Mozart bir bestecidir.", True)
    assert cut_response("Mozart kimdir?\nAlaz: Mozart bir bes", "Mozart kimdir?") == ("Mozart bir bes", False)
    assert cut_response("Mozart kim", "Mozart kimdir?") == ("", False)  # tekrar yazılıyor olabilir
    assert cut_response("Alaz: Mozart kimdir?\n\n", "mozart kimdir") == ("", True)
    assert cut_response("Alaz: Merhaba!\nKullanıcı: x", "Selam") == ("Merhaba!", True)


def test_respond_skips_question_echo_and_stops_at_next_role():
    text = "Selam?\nAlaz: Merhaba!\nAlaz: fazla"
    tokenizer = CharacterTokenizer.from_text(text + "Kullanıcı: ")

    class Scripted(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(block_size=256)
            self.calls = 0

        def generate(self, ids, count, temperature, top_k):
            token = tokenizer.stoi[text[self.calls]]
            self.calls += 1
            return torch.cat((ids, torch.tensor([[token]])), dim=1)

    model = Scripted()
    assert respond(model, tokenizer, "Kullanıcı: Selam?\nAlaz: ", question="Selam?") == "Merhaba!"
    assert model.calls == len("Selam?\nAlaz: Merhaba!\nAlaz:")


@pytest.mark.parametrize("text, expected", [
    ("istanbul", ["istanbul", "İstanbul"]),
    ("ırak", ["ırak", "Irak"]),
    ("wolfgang amadeus mozart", ["wolfgang amadeus mozart", "Wolfgang amadeus mozart", "Wolfgang Amadeus Mozart"]),
    ("Irak", ["Irak"]),
])
def test_case_variants_use_turkish_dotted_dotless_i(text, expected):
    assert case_variants(text) == expected


@pytest.mark.parametrize("question, topic", [
    ("Mozart kimdir?", "Mozart"),
    ("ankara nedir?", "ankara"),
    ("istanbul nerededir?", "istanbul"),
    ("Peki Irak hakkında bilgi verir misin?", "Irak"),
    ("Afrika hakkında", "Afrika"),
    ("selam nasılsın", None),
    ("bana bir şaka yap", None),
    ("bu nedir?", None),
])
def test_extract_topic(question, topic):
    assert extract_topic(question) == topic


def test_title_matching_is_case_and_turkish_i_insensitive(index):
    for query in ("istanbul", "İSTANBUL", "Istanbul"):
        assert index.search(case_variants(query)).title == "İstanbul"
    assert index.search(case_variants("ırak")).title == "Irak"
    assert index.search("irak").title == "Irak"
    assert fold("İstanbul'un ŞEHRİ") == fold("istanbul'un şehri")


def test_unique_base_title_and_bm25_fallback_and_rejections(index):
    assert index.search("Aleksandr Nevskiy").title == "Aleksandr Nevskiy (film)"
    assert index.search("Wolfgang Mozart").how == "bm25"
    assert index.search("Wolfgang Mozart").title == "Wolfgang Amadeus Mozart"
    assert index.search("Maitake").title == "Maitake"
    assert index.search("Ankara") is None  # yalnızca başka bir maddenin başlığında geçiyor
    assert index.search("Mozart") is None  # düşük kapsama: yanlış kişi yerine model
    assert index.search("Bugün hava nasıl") is None
    assert index.search("") is None


def test_retrieve_answer_returns_first_sentences_and_title(index):
    answer, title = retrieve_answer(index, "istanbul nerededir?")
    assert title == "İstanbul"
    assert answer == "İstanbul, Türkiye'nin en kalabalık şehridir. Marmara kıyısında yer alır. Üçüncü cümle."
    assert retrieve_answer(index, "Irak hakkında bilgi verir misin?")[1] == "Irak"
    assert retrieve_answer(index, "Ankara nedir?") is None
    assert retrieve_answer(index, "selam nasılsın") is None
    assert retrieve_answer(index, "bana bir şaka yap") is None


def test_first_sentences_ignores_initials_digits_and_abbreviations():
    text = "I. Louis (d. 1958) 3. yüzyılda Dr. Ali ile yaşadı. İkinci cümle. Üçüncü. Dördüncü cümle."
    assert first_sentences(text) == "I. Louis (d. 1958) 3. yüzyılda Dr. Ali ile yaşadı. İkinci cümle. Üçüncü."
    assert first_sentences("Tek cümle") == "Tek cümle"
    assert len(first_sentences("kelime " * 400)) <= 502


def test_index_is_saved_once_and_reloaded(tmp_path):
    data, saved = tmp_path / "data.txt", tmp_path / "ck" / "retrieval_index.json.gz"
    data.write_text(CORPUS, encoding="utf-8")
    first = load_or_build(data, saved)
    assert saved.exists()
    mtime = saved.stat().st_mtime_ns
    data.unlink()  # veri olmadan da kayıtlı dizin yüklenir
    second = load_or_build(data, saved)
    assert saved.stat().st_mtime_ns == mtime
    assert second.records == first.records and second.search("istanbul").title == "İstanbul"


def test_index_rebuilds_when_source_changes(tmp_path):
    data, saved = tmp_path / "data.txt", tmp_path / "retrieval_index.json.gz"
    data.write_text(CORPUS, encoding="utf-8")
    load_or_build(data, saved)
    data.write_text(CORPUS + "Kullanıcı: Konya nedir?\nAlaz: Konya bir ildir.\n\n", encoding="utf-8")
    assert load_or_build(data, saved).search("konya").title == "Konya"


def test_format_prompt_bpe_has_no_trailing_space_and_filter_skips_bpe_vocab():
    from chat import filter_input, format_prompt

    assert format_prompt([], "Selam", 256).endswith("\nAlaz: ")
    assert format_prompt([], "Selam", 256, trailing_space=False).endswith("\nAlaz:")

    class BpeLike:  # stoi yok: sözlük dışı karakter süzülmez
        pass

    assert filter_input("Merhaba 🙂", BpeLike()) == ("Merhaba 🙂", "")


def test_v3_question_forms_ranking_and_title_gating():
    corpus = (
        "Kullanıcı: Cájar nerede?\nAlaz: Cájar, Granada'ya bağlı bir komündür.\n\n"
        "Kullanıcı: Bana Sadun Tanju konusunu anlat.\nAlaz: Sadun Tanju bir yazardır.\n\n"
        "Kullanıcı: liesl karlstadt hakkında bilgi ver.\nAlaz: Liesl Karlstadt bir oyuncudur.\n\n"
        "Kullanıcı: Sen kim?\nAlaz: Ben Alaz.\n\n"
        "Kullanıcı: .istanbul nedir?\nAlaz: Üst düzey alan adıdır.\n\n"
        "Kullanıcı: İstanbul nedir?\nAlaz: İstanbul, Türkiye'de bir şehirdir.\n\n"
        "Kullanıcı: istanbul kimdir?\nAlaz: kısa\n\n"
        "Ankara, Türkiye'nin başkentidir ve İç Anadolu'da yer alır. Nüfusu yüksektir.\n\n"
        "Konya, Türkiye'nin bir ilidir ve Orta Anadolu'da yer alır. Nüfusu yüksektir.\n\n"
    )
    titles = frozenset({fold("Ankara")})
    gated = RetrievalIndex(parse_corpus(corpus, titles))
    assert gated.search("ankara").title == "Ankara" and gated.search("konya") is None
    assert RetrievalIndex(parse_corpus(corpus)).search("konya").title == "Konya"
    assert gated.search("cájar").title == "Cájar"
    assert gated.search("Sadun Tanju").title == "Sadun Tanju"
    assert gated.search("Liesl Karlstadt").title == "liesl karlstadt"
    assert gated.search("sen") is None
    assert gated.search("istanbul").title == "İstanbul"  # '.istanbul' ve tek cümlelik kayıt değil
    assert [extract_topic(q) for q in ("Cájar nerede?", "Bana Sadun Tanju konusunu anlat.", "Zeynep kim?")] == [
        "Cájar", "Sadun Tanju", "Zeynep"]


def test_bm25_rejects_stem_collisions_and_comma_qualified_titles():
    index = RetrievalIndex(parse_corpus(
        "Kullanıcı: Zeynelezir, Yardımlı nedir?\nAlaz: Zeynelezir bir köydür.\n\n"
        "Kullanıcı: Atatürk, Sarayköy nedir?\nAlaz: Atatürk bir mahalledir.\n\n"
        "Kullanıcı: Wolfgang Amadeus Mozart nedir?\nAlaz: Mozart Avusturyalı bir besteciydi.\n\n"
    ))
    assert index.search("Zeyneller") is None
    assert index.search("Atatürk") is None
    assert index.search("Wolfgang Mozart").title == "Wolfgang Amadeus Mozart"


FREE_CORPUS = (
    "Kullanıcı: Ankara nedir?\nAlaz: Ankara, Türkiye'nin başkentidir. İç Anadolu'da yer alır.\n\n"
    "Kullanıcı: İstanbul nedir?\nAlaz: İstanbul, Türkiye'nin en kalabalık şehridir.\n\n"
    "Kullanıcı: Merhaba nedir?\nAlaz: Merhaba, bir selamlama sözüdür.\n\n"
    "Kullanıcı: Şaka (film) nedir?\nAlaz: Bir filmdir.\n\n"
    "Kullanıcı: Kimsin nedir?\nAlaz: Bu bir başlık değildir.\n\n"
)


@pytest.mark.parametrize("text", [
    "ankara neresi", "ankara neresi?", "ankara", "Ankara", "ANKARA", "ankara ne?", "ankara nedir?",
    "Ankara hakkında anlat", "ankara'yı anlat".replace("'yı", ""), "bana ankara bilgi ver",
    "peki ankara nerede",
])
def test_free_form_input_finds_title_without_question_pattern(text):
    from chat import retrieve_answer

    found = retrieve_answer(RetrievalIndex(parse_corpus(FREE_CORPUS)), text)
    assert found == ("Ankara, Türkiye'nin başkentidir. İç Anadolu'da yer alır.", "Ankara"), text


def test_istanbul_hakkinda_anlat_and_smalltalk_and_non_titles():
    from chat import is_smalltalk, retrieve_answer

    index = RetrievalIndex(parse_corpus(FREE_CORPUS))
    assert retrieve_answer(index, "İstanbul hakkında anlat")[1] == "İstanbul"
    assert retrieve_answer(index, "istanbul")[1] == "İstanbul"
    for text in ("merhaba", "Merhaba!", "selam nasılsın", "sen kimsin?", "bugün hava nasıl", "mozart",
                 "bana bir şaka anlat", "bana bir şaka yap"):
        assert retrieve_answer(index, text) is None, text
    assert is_smalltalk("Selam nasılsın?") and is_smalltalk("teşekkürler") and not is_smalltalk("bugün hava nasıl")
    assert not is_smalltalk("ankara") and not is_smalltalk("")


def test_cut_response_drops_question_echo_with_repeated_words():
    assert cut_response("Mozart kimdir kimdir?\n\n", "Mozart kimdir?") == ("", True)
    assert cut_response("Ankara başkenttir.\n\n", "Ankara") == ("Ankara başkenttir.", True)


def _fake_respond(monkeypatch, outputs):
    import chat

    calls = []

    def fake(model, tokenizer, prompt, question=None, **kwargs):
        calls.append(prompt)
        return outputs[len(calls) - 1]

    monkeypatch.setattr(chat, "respond", fake)
    return calls


def test_generate_reply_regenerates_without_history_on_copy(monkeypatch):
    from chat import generate_reply

    model = SimpleNamespace(config=SimpleNamespace(block_size=256))
    history = [("ankara neresi", "Ankara başkenttir."), ("ankara", "Ankara bir şehirdir.")]
    calls = _fake_respond(monkeypatch, ["ankara bir şehirdir", "Yeni cevap."])
    assert generate_reply(model, None, history, "mozart") == "Yeni cevap."
    assert "Kullanıcı: ankara neresi" in calls[0] and calls[1] == "Kullanıcı: mozart\nAlaz: "


def test_generate_reply_gives_up_after_second_copy_or_empty(monkeypatch):
    from chat import generate_reply

    model = SimpleNamespace(config=SimpleNamespace(block_size=256))
    history = [("a", "Aynı cevap.")]
    _fake_respond(monkeypatch, ["Aynı cevap.", "aynı cevap"])
    assert generate_reply(model, None, history, "x") is None
    _fake_respond(monkeypatch, ["", ""])
    assert generate_reply(model, None, [], "x") is None
    _fake_respond(monkeypatch, ["Bir cevap."])
    assert generate_reply(model, None, [], "x", trailing_space=False) == "Bir cevap."


def test_generate_reply_rejects_near_copy_with_one_word_changed(monkeypatch):
    from chat import generate_reply

    model = SimpleNamespace(config=SimpleNamespace(block_size=256))
    old = "Ankara, Türkiye'nin başkenti ve Ankara ilinin merkezi olan şehirdir. İç Anadolu'da yer alır."
    history = [("ankara", old)]
    copied = old.replace("Ankara,", "Mozart,", 1)
    calls = _fake_respond(monkeypatch, [copied, "Mozart bir bestecidir."])
    assert generate_reply(model, None, history, "mozart") == "Mozart bir bestecidir."
    assert len(calls) == 2
