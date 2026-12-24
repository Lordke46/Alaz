import json
import bz2
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from alaz import (BPETokenizer, CharacterLanguageModel, CharacterTokenizer, ModelConfig,
                  count_parameters, get_batch, load_checkpoint, preset_config,
                  save_checkpoint, train_main)
from tools.prepare_v3_dump import article_questions, lead_answer, legacy_dialogues


@pytest.fixture
def bpe():
    return BPETokenizer.from_texts(["Kullanıcı: Ankara nedir?\nAlaz: Ankara Türkiye'nin başkentidir.\n\nçğıİöşü ÇĞIİÖŞÜ"] * 8, 320)


def test_bpe_roundtrip_turkish_whitespace_and_unseen_unicode(bpe):
    text = "çğıİöşü ÇĞIİÖŞÜ\nKullanıcı: ankara nedir?\nAlaz: \t  🙂中\n\n"
    assert bpe.decode(bpe.encode(text)) == text
    assert bpe.encode("ı") != bpe.encode("i")
    assert bpe.encode("") == []


def test_25m_parameter_count_tying_and_legacy_presets():
    config = preset_config(8000, "25m")
    model = CharacterLanguageModel(config)
    assert config == ModelConfig(8000, n_layer=8, n_embd=512, n_head=8, block_size=512, dropout=0.0)
    assert sum(p.numel() for p in model.parameters()) == count_parameters(config) == 29_578_240
    assert model.lm_head.weight is model.token_embedding.weight
    assert count_parameters(preset_config(100, "1m")) == 1_035_936
    assert count_parameters(preset_config(100, "10m")) == 10_784_256


def test_bpe_checkpoint_is_self_contained_and_preserves_logits(tmp_path, bpe):
    model = CharacterLanguageModel(ModelConfig(bpe.vocab_size, n_layer=1, n_embd=16, n_head=4, block_size=32, dropout=0.0)).eval()
    ids = torch.tensor([bpe.encode("çğıİöşü")])
    expected = model(ids)[0]
    checkpoint = tmp_path / "v3.pt"
    save_checkpoint(checkpoint, model, bpe, 3, 2.0, 2.1, "25m")
    loaded, tokenizer, metadata = load_checkpoint(checkpoint, torch.device("cpu"))
    assert metadata["tokenizer"]["type"] == "bpe"
    assert metadata["model_version"] == "3"
    assert tokenizer.decode(tokenizer.encode("çğıİöşü\n\n")) == "çğıİöşü\n\n"
    assert torch.equal(loaded(ids)[0], expected)
    assert not (tmp_path / "v3.pt.tmp").exists()


@pytest.mark.parametrize("preset", ["1m", "10m"])
def test_char_legacy_checkpoint_without_tokenizer_field(tmp_path, preset):
    tokenizer = CharacterTokenizer.from_text("çğıİöşü abc\n")
    model = CharacterLanguageModel(ModelConfig(tokenizer.vocab_size, n_layer=1, n_embd=16, n_head=4, block_size=8))
    checkpoint = tmp_path / "legacy.pt"
    save_checkpoint(checkpoint, model, tokenizer, 7, 1.0, 1.2, preset)
    payload = torch.load(checkpoint, weights_only=True)
    assert payload.pop("tokenizer")["type"] == "char"
    torch.save(payload, checkpoint)
    loaded, token, metadata = load_checkpoint(checkpoint, torch.device("cpu"))
    assert token.decode(token.encode("çğıİöşü")) == "çğıİöşü"
    assert loaded.config == model.config and metadata["step"] == 7


def test_memmap_batches_have_shifted_targets(tmp_path):
    path = tmp_path / "tokens.bin"
    np.arange(100, dtype="<u2").tofile(path)
    corpus = np.memmap(path, mode="r", dtype="<u2")
    x, y = get_batch(corpus, 4, 8, torch.device("cpu"))
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(y, x + 1)


def test_qa_variants_lead_and_legacy_dialogues(tmp_path):
    questions = article_questions("Ankara", "Ankara Türkiye'nin başkentidir.")
    assert "Ankara nedir?" in questions and "ankara nedir?" in questions
    assert "Ankara nerededir?" in questions and "ankara hakkında bilgi ver." in questions
    assert "Örnek Kişi kimdir?" in article_questions("Örnek Kişi", "Örnek Kişi bir yazardır.")
    assert lead_answer("Örnek (d. 1900) bir yazardır. İkinci cümle. Üçüncü cümle.", 2) == "Örnek (d. 1900) bir yazardır. İkinci cümle."
    legacy = tmp_path / "data.txt"
    legacy.write_text("Düzyazı.\n\nKullanıcı: Merhaba\nAlaz: Selam!\n\nDaha fazla düzyazı.\n", encoding="utf-8")
    assert legacy_dialogues(legacy) == ["Kullanıcı: Merhaba\nAlaz: Selam!\n\n"]


def test_dump_cleaning_uses_only_main_articles_and_keeps_legacy(tmp_path):
    dump = tmp_path / "raw.xml.bz2"
    text = "Ankara Türkiye'nin başkentidir. İç Anadolu bölgesinde yer alır."
    xml = (f'<mediawiki xmlns="urn:mediawiki"><page><title>Ankara</title><ns>0</ns><id>1</id>'
           f'<revision><id>2</id><text>{text}</text></revision></page>'
           f'<page><title>Tartışma:Ankara</title><ns>1</ns><id>3</id><revision><id>4</id>'
           '<text>Bu tartışma metni korpusa alınmamalı.</text></revision></page></mediawiki>')
    dump.write_bytes(bz2.compress(xml.encode()))
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "data.txt").write_text("Kullanıcı: Merhaba\nAlaz: Selam!\n\n", encoding="utf-8")
    (legacy / "sources.md").write_text("", encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "tools/prepare_v3_dump.py"
    subprocess.run([sys.executable, "-I", str(script), "--dump", str(dump), "--out", str(tmp_path / "out"),
                    "--legacy", str(legacy / "data.txt"), "--sources", str(legacy / "sources.md")], check=True, capture_output=True)
    corpus = (tmp_path / "out/train.txt").read_text(encoding="utf-8")
    assert text in corpus and "Bu tartışma metni" not in corpus
    assert "Kullanıcı: Merhaba\nAlaz: Selam!\n\n" in corpus
    manifest = [json.loads(line) for line in (tmp_path / "out/articles.jsonl").read_text(encoding="utf-8").splitlines()]
    assert manifest[0]["revision"] == 2 and len(manifest) == 1


def test_short_bpe_training_and_resume(tmp_path, bpe):
    (tmp_path / "tokenizer.json").write_text(json.dumps(bpe.to_dict()), encoding="utf-8")
    (tmp_path / "summary.json").write_text("{}", encoding="utf-8")
    tokens = bpe.encode("Kullanıcı: Ankara nedir?\nAlaz: Ankara Türkiye'nin başkentidir.\n\n") * 16
    for split in ("train", "val"):
        np.asarray(tokens, dtype="<u2").tofile(tmp_path / f"{split}.bin")
    checkpoint = tmp_path / "trained.pt"
    metrics = tmp_path / "metrics.json"
    args = ["--preset", "25m", "--data-dir", str(tmp_path), "--device", "cpu", "--n-layer", "1",
            "--n-embd", "16", "--n-head", "4", "--context", "8", "--batch-size", "2",
            "--eval-iters", "1", "--eval-interval", "2", "--max-new-tokens", "0",
            "--out", str(checkpoint), "--metrics-out", str(metrics)]
    train_main(args + ["--steps", "2"])
    train_main(args + ["--steps", "3", "--resume", str(checkpoint)])
    _, tokenizer, payload = load_checkpoint(checkpoint, torch.device("cpu"))
    assert payload["step"] == 3 and payload["tokenizer"]["type"] == "bpe"
    assert "optimizer_state_dict" in payload
    assert json.loads(metrics.read_text())["completed_steps"] == 3
    assert tokenizer.decode(tokenizer.encode("Türkçe")) == "Türkçe"


def test_grad_accum_and_fp16_cpu_validation(tmp_path, bpe):
    (tmp_path / "tokenizer.json").write_text(json.dumps(bpe.to_dict()), encoding="utf-8")
    (tmp_path / "summary.json").write_text("{}", encoding="utf-8")
    tokens = bpe.encode("Kullanıcı: Merhaba\nAlaz: Selam!\n\n") * 16
    for split in ("train", "val"):
        np.asarray(tokens, dtype="<u2").tofile(tmp_path / f"{split}.bin")
    checkpoint = tmp_path / "accum.pt"
    metrics = tmp_path / "accum_metrics.json"
    base_args = ["--preset", "25m", "--data-dir", str(tmp_path), "--device", "cpu", "--n-layer", "1",
                 "--n-embd", "16", "--n-head", "4", "--context", "8", "--batch-size", "2",
                 "--grad-accum", "2", "--eval-iters", "1", "--eval-interval", "2",
                 "--max-new-tokens", "0", "--steps", "2", "--out", str(checkpoint),
                 "--metrics-out", str(metrics)]
    train_main(base_args)
    payload = json.loads(metrics.read_text())
    assert payload["grad_accum"] == 2
    assert payload["tokens_per_step"] == 32
    assert payload["tokens_per_second"] > 0
    assert payload["compiled"] is False
    load_checkpoint(checkpoint, torch.device("cpu"))
    with pytest.raises(SystemExit):
        train_main(base_args + ["--precision", "fp16"])
