import math

import pytest
import torch

from alaz import (
    CharacterLanguageModel,
    CharacterTokenizer,
    ModelConfig,
    count_parameters,
    encode_and_split,
    load_checkpoint,
    read_corpus,
    save_checkpoint,
    generate_main,
    train_main,
)


def make_config(vocab_size=100, **overrides):
    values = {
        "vocab_size": vocab_size,
        "n_layer": 4,
        "n_embd": 144,
        "n_head": 4,
        "block_size": 128,
        "dropout": 0.0,
    }
    values.update(overrides)
    return ModelConfig(**values)


def test_forward_shape_and_default_parameter_count():
    config = make_config()
    model = CharacterLanguageModel(config)
    tokens = torch.randint(config.vocab_size, (2, 17))
    logits, loss = model(tokens, tokens)

    assert logits.shape == (2, 17, config.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    actual = sum(parameter.numel() for parameter in model.parameters())
    assert actual == count_parameters(config) == 1_035_936
    assert 900_000 <= actual <= 1_100_000


def test_random_initialization_loss_is_near_uniform_baseline():
    torch.manual_seed(7)
    vocab_size = 32
    config = make_config(vocab_size=vocab_size, n_layer=2, n_embd=32, n_head=4, block_size=16)
    model = CharacterLanguageModel(config)
    tokens = torch.randint(vocab_size, (16, 16))
    next_tokens = torch.randint(vocab_size, (16, 16))
    _, loss = model(tokens, next_tokens)

    assert loss is not None and torch.isfinite(loss)
    assert abs(loss.item() - math.log(vocab_size)) < 0.2


def test_generation_length_vocab_and_long_prompt_context_crop():
    config = make_config(vocab_size=11, n_layer=1, n_embd=16, n_head=4, block_size=4)
    model = CharacterLanguageModel(config).eval()
    seen_lengths = []
    model.register_forward_pre_hook(lambda _module, inputs: seen_lengths.append(inputs[0].shape[1]))
    prompt = torch.tensor([[1, 2, 3, 4, 5, 6]])

    generated = model.generate(prompt, max_new_tokens=5, temperature=0.8, top_k=3)

    assert generated.shape == (1, 11)
    assert torch.all((generated >= 0) & (generated < config.vocab_size))
    assert seen_lengths == [4, 4, 4, 4, 4]


def test_checkpoint_round_trip_preserves_logits_dictionary_and_config(tmp_path):
    text = "çğıİöşü ÇĞIİÖŞÜ abc"
    tokenizer = CharacterTokenizer.from_text(text)
    config = make_config(
        vocab_size=len(tokenizer.itos), n_layer=1, n_embd=16, n_head=4, block_size=8
    )
    model = CharacterLanguageModel(config).eval()
    inputs = torch.tensor([tokenizer.encode("çğıİ")])
    expected, _ = model(inputs)
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, tokenizer, step=3, train_loss=1.2, val_loss=1.4)

    loaded, loaded_tokenizer, metadata = load_checkpoint(path, torch.device("cpu"))
    actual, _ = loaded(inputs)

    assert torch.equal(expected, actual)
    assert loaded_tokenizer.stoi == tokenizer.stoi
    assert loaded_tokenizer.itos == tokenizer.itos
    assert loaded.config == config
    assert metadata["step"] == 3
    assert metadata["model_name"] == "Alaz-1M v1"


def test_turkish_unicode_characters_round_trip_exactly():
    text = "çğıİöşü ÇĞIİÖŞÜ i"
    tokenizer = CharacterTokenizer.from_text(text)

    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert len(tokenizer.encode("ç")) == 1
    assert tokenizer.encode("ı") != tokenizer.encode("i")


def test_read_corpus_reports_missing_empty_short_and_non_utf8(tmp_path):
    with pytest.raises(FileNotFoundError, match="data.txt"):
        read_corpus(tmp_path / "missing.txt")

    empty = tmp_path / "empty.txt"
    empty.write_text("  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="boş"):
        read_corpus(empty)

    short = tmp_path / "short.txt"
    short.write_text("kısa", encoding="utf-8")
    with pytest.raises(ValueError, match="çok kısa"):
        read_corpus(short)

    invalid = tmp_path / "invalid.txt"
    invalid.write_bytes(b"\xff\xfe\x81")
    with pytest.raises(ValueError, match="UTF-8"):
        read_corpus(invalid)


def test_split_rejects_corpus_with_short_validation_context():
    text = "Türkçe metin örneği. " * 5
    tokenizer = CharacterTokenizer.from_text(text)

    with pytest.raises(ValueError, match=r"doğrulama.*context\+1"):
        encode_and_split(text, tokenizer, block_size=20)


@pytest.mark.parametrize(
    "config, message",
    [
        (ModelConfig(vocab_size=8, n_embd=10, n_head=3), "tam bölünmeli"),
        (ModelConfig(vocab_size=8, n_layer=0), "n_layer"),
        (ModelConfig(vocab_size=8, block_size=0), "block_size"),
        (ModelConfig(vocab_size=8, dropout=1.0), "dropout"),
    ],
)
def test_invalid_model_dimensions_are_rejected(config, message):
    with pytest.raises(ValueError, match=message):
        config.validate()


def test_train_and_generate_cli_end_to_end_with_turkish_synthetic_corpus(tmp_path, capsys):
    corpus_path = tmp_path / "turkce-sentetik.txt"
    corpus_path.write_text(
        "Türkçe karakterler: ç, ğ, ı, İ, ö, ş, ü. Eğitim örneği.\n" * 8,
        encoding="utf-8",
    )
    checkpoint_path = tmp_path / "alaz-test.pt"

    train_main(
        [
            "--data", str(corpus_path),
            "--n-layer", "1",
            "--n-embd", "16",
            "--n-head", "4",
            "--context", "8",
            "--steps", "3",
            "--eval-interval", "1",
            "--eval-iters", "1",
            "--batch-size", "2",
            "--device", "cpu",
            "--max-new-tokens", "10",
            "--out", str(checkpoint_path),
        ]
    )

    assert checkpoint_path.is_file()
    train_output = capsys.readouterr().out
    for expected in ("Alaz-1M v1", "Parametre:", "hedef:", "train loss", "val loss"):
        assert expected in train_output

    generate_main(
        [
            "--checkpoint", str(checkpoint_path),
            "--prompt", "Türkçe",
            "--max-new-tokens", "5",
            "--device", "cpu",
        ]
    )
    generated_output = capsys.readouterr().out
    assert "Alaz-1M v1 üretimi" in generated_output
    assert "Türkçe" in generated_output


def test_train_cli_missing_data_exits_with_data_txt_guidance(tmp_path, capsys):
    missing_path = tmp_path / "missing.txt"

    with pytest.raises(SystemExit) as exc_info:
        train_main(["--data", str(missing_path), "--steps", "1"])

    assert exc_info.value.code == 2
    stderr = capsys.readouterr().err
    assert "data.txt adında UTF-8 düz metin" in stderr
    assert "python train.py --data data.txt" in stderr
