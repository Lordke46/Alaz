"""Alaz: karakter veya gömülü BPE tokenizer ile decoder-only Transformer."""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_NAME = "Alaz-1M v1"
MODEL_VERSION = "1"
TARGET_PARAMETERS = 1_000_000
PRESETS = {
    "1m": dict(n_layer=4, n_embd=144, n_head=4, block_size=128, dropout=0.1),
    "10m": dict(n_layer=6, n_embd=384, n_head=6, block_size=256, dropout=0.1),
    "25m": dict(n_layer=8, n_embd=512, n_head=8, block_size=512, dropout=0.0),
}


def preset_config(vocab_size: int, preset: str = "1m", **overrides: Any) -> "ModelConfig":
    values = PRESETS[preset] | {key: value for key, value in overrides.items() if value is not None}
    return ModelConfig(vocab_size=vocab_size, **values)


def model_label(preset: str) -> str:
    return {"1m": MODEL_NAME, "10m": "Alaz-10M v2", "25m": "Alaz-25M v3"}[preset]


def model_version(preset: str) -> str:
    return {"1m": "1", "10m": "2", "25m": "3"}[preset]


def learning_rate(step: int, total_steps: int, warmup_steps: int, peak_lr: float) -> float:
    """1 tabanlı adımlar: doğrusal warmup, ardından %10 tabanına cosine decay."""
    warmup_steps = min(warmup_steps, max(0, total_steps - 1))
    if step <= warmup_steps:
        return peak_lr * step / warmup_steps
    progress = min(1.0, max(0.0, (step - warmup_steps) / (total_steps - warmup_steps)))
    return peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


@dataclass
class ModelConfig:
    """Transformer'ın eğitim ve çıkarım sırasında kullanılan boyutları."""

    vocab_size: int
    n_layer: int = 4
    n_embd: int = 144
    n_head: int = 4
    block_size: int = 128
    dropout: float = 0.1

    def validate(self) -> None:
        for name in ("vocab_size", "n_layer", "n_embd", "n_head", "block_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} sıfırdan büyük bir tam sayı olmalı.")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd, n_head değerine tam bölünmeli.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout 0 ile 1 arasında olmalı (1 hariç).")


class CharacterTokenizer:
    """Metni Unicode kod noktalarına böler; normalizasyon uygulamaz."""

    def __init__(self, itos: list[str]):
        if not itos or any(len(char) != 1 for char in itos):
            raise ValueError("Karakter sözlüğü boş olamaz ve her token tek karakter olmalı.")
        if len(set(itos)) != len(itos):
            raise ValueError("Karakter sözlüğünde tekrar eden karakter var.")
        self.itos = list(itos)
        self.stoi = {char: index for index, char in enumerate(self.itos)}

    @classmethod
    def from_text(cls, text: str) -> "CharacterTokenizer":
        if not text:
            raise ValueError("Veri dosyası boş. UTF-8 metin ekleyip yeniden deneyin.")
        return cls(sorted(set(text)))

    def encode(self, text: str) -> list[int]:
        unknown = next((char for char in text if char not in self.stoi), None)
        if unknown is not None:
            raise ValueError(f"Başlangıç metnindeki {unknown!r} karakteri sözlükte yok.")
        return [self.stoi[char] for char in text]

    def decode(self, ids: list[int]) -> str:
        try:
            return "".join(self.itos[index] for index in ids)
        except (IndexError, TypeError) as exc:
            raise ValueError("Üretim dizisinde sözlük dışı bir token var.") from exc

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "char", "itos": self.itos}


class BPETokenizer:
    """Byte-level BPE: Unicode ve satır sonları kayıpsız, tüm yapı checkpoint'te."""

    def __init__(self, tokenizer_json: str):
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError("BPE için aynı Python ortamına 'pip install tokenizers' uygulayın.") from exc
        self._tokenizer = Tokenizer.from_str(tokenizer_json)

    @classmethod
    def from_texts(cls, texts: Iterable[str], vocab_size: int = 8000) -> "BPETokenizer":
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size, min_frequency=2, show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tokenizer.train_from_iterator(texts, trainer=trainer)
        return cls(tokenizer.to_str())

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=False)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "bpe", "tokenizer_json": self._tokenizer.to_str()}


Tokenizer = CharacterTokenizer | BPETokenizer


def tokenizer_from_dict(payload: dict[str, Any]) -> Tokenizer:
    if payload.get("type") == "char":
        return CharacterTokenizer(payload["itos"])
    if payload.get("type") == "bpe":
        return BPETokenizer(payload["tokenizer_json"])
    raise ValueError("Bilinmeyen tokenizer türü; char veya bpe bekleniyor.")


class CausalSelfAttention(nn.Module):
    """Birden çok causal attention head'ini tek QKV izdüşümünde hesaplar."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_size = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, channels = x.shape
        q, k, v = self.qkv(x).split(self.n_embd, dim=-1)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(batch, time, self.n_head, self.head_size).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)
        output = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.attn_dropout.p if self.training else 0.0,
        )
        output = output.transpose(1, 2).contiguous().view(batch, time, channels)
        return self.resid_dropout(self.proj(output))


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attention = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.feed_forward = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.ln1(x))
        return x + self.feed_forward(self.ln2(x))


class CharacterLanguageModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.Sequential(*(TransformerBlock(config) for _ in range(config.n_layer)))
        self.final_norm = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Giriş ve çıkış aynı matrisi paylaşır; vocab_size * n_embd kadar ağırlık tasarrufu.
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self, token_ids: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, time = token_ids.shape
        if time > self.config.block_size:
            raise ValueError("Girdi uzunluğu block_size değerini aşamaz.")
        positions = torch.arange(time, device=token_ids.device)
        hidden = self.token_embedding(token_ids) + self.position_embedding(positions)
        hidden = self.final_norm(self.blocks(hidden))
        logits = self.lm_head(hidden)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size), targets.reshape(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        if token_ids.ndim != 2 or token_ids.shape[1] == 0:
            raise ValueError("Üretim başlangıcı boş olmayan (B, T) token tensörü olmalı.")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens negatif olamaz.")
        if temperature <= 0 or not math.isfinite(temperature):
            raise ValueError("temperature sıfırdan büyük ve sonlu olmalı.")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k sıfırdan büyük olmalı.")

        for _ in range(max_new_tokens):
            # Prompt uzunsa yalnızca modelin context penceresini kullan.
            context = token_ids[:, -self.config.block_size :]
            logits, _ = self(context)
            next_logits = logits[:, -1, :] / temperature
            if top_k is not None:
                count = min(top_k, next_logits.shape[-1])
                threshold = torch.topk(next_logits, count, dim=-1).values[:, -1, None]
                next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))
            probabilities = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            token_ids = torch.cat((token_ids, next_token), dim=1)
        return token_ids


def count_parameters(config: ModelConfig) -> int:
    """Weight tying hesaba katılarak öğrenilebilir ağırlıkları formülle sayar."""
    config.validate()
    # Token ve pozisyon embedding'leri; LM head token embedding'iyle bağlıdır.
    total = config.vocab_size * config.n_embd + config.block_size * config.n_embd
    # QKV, attention izdüşümü, 4x MLP ve iki LayerNorm (bias'lar dahil).
    total += config.n_layer * (12 * config.n_embd**2 + 13 * config.n_embd)
    # Son LayerNorm.
    return total + 2 * config.n_embd


def read_corpus(path: str | Path) -> str:
    corpus_path = Path(path)
    if not corpus_path.is_file():
        raise FileNotFoundError(
            f"Veri dosyası bulunamadı: {corpus_path}\n"
            "Proje köküne data.txt adında UTF-8 düz metin koyun. Kendi yazdığınız "
            "veya kullanım lisansı uygun metni kullanın; örnek biçim için "
            "data.example.txt dosyasına bakın. Örnek komut: "
            "python train.py --data data.txt --steps 1000 --prompt 'Merhaba'"
        )
    try:
        text = corpus_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{corpus_path} UTF-8 olarak okunamadı; dosyayı UTF-8 kaydedin.") from exc
    if not text.strip():
        raise ValueError(f"{corpus_path} boş. UTF-8 düz metin ekleyip yeniden deneyin.")
    if len(text) < 10:
        raise ValueError(
            f"Veri çok kısa ({len(text)} Unicode karakter). En az 10 karakter ekleyin; "
            "eğitim için genellikle çok daha uzun, lisansı uygun bir metin gerekir."
        )
    return text


def encode_and_split(
    text: str, tokenizer: Tokenizer, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if block_size <= 0:
        raise ValueError("context/block_size sıfırdan büyük olmalı.")
    ids = tokenizer.encode(text)
    split_at = int(0.9 * len(ids))
    train_ids, val_ids = ids[:split_at], ids[split_at:]
    required = block_size + 1
    if len(train_ids) < required or len(val_ids) < required:
        raise ValueError(
            "Korpus context ve doğrulama bölümü için yetersiz: %90/%10 ayrımında "
            f"eğitim={len(train_ids)}, doğrulama={len(val_ids)} karakter; her parça "
            f"en az context+1={required} karakter olmalı. Daha uzun metin kullanın "
            "veya --context değerini düşürün."
        )
    return torch.tensor(train_ids, dtype=torch.long), torch.tensor(val_ids, dtype=torch.long)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA istendi ancak kullanılabilir bir CUDA cihazı yok.")
    mps = getattr(torch.backends, "mps", None)
    if requested == "mps" and (mps is None or not mps.is_available()):
        raise ValueError("MPS istendi ancak Apple Silicon MPS desteği kullanılamıyor.")
    return torch.device(requested)


def get_batch(
    data: Any, batch_size: int, block_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - block_size
    if max_start <= 0:
        raise ValueError("Batch için veri parçası context+1 karakterden kısa.")
    if not isinstance(data, torch.Tensor):
        # uint16 memmap korpus GPU belleğine taşınmaz; yalnızca batch kopyalanır.
        import numpy as np
        starts = torch.randint(max_start, (batch_size,)).numpy()
        indices = starts[:, None] + np.arange(block_size + 1)
        tokens = torch.from_numpy(np.array(data[indices], dtype=np.int64)).to(device)
        return tokens[:, :-1], tokens[:, 1:]
    starts = torch.randint(max_start, (batch_size,), device=data.device)
    offsets = torch.arange(block_size, device=data.device)
    x = data[starts[:, None] + offsets].to(device)
    y = data[starts[:, None] + offsets + 1].to(device)
    return x, y


@torch.no_grad()
def estimate_loss(
    model: CharacterLanguageModel,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    batch_size: int,
    eval_iters: int,
    device: torch.device,
) -> tuple[float, float]:
    was_training = model.training
    model.eval()
    losses: dict[str, float] = {}
    try:
        for name, data in (("train", train_data), ("val", val_data)):
            values = []
            for _ in range(eval_iters):
                x, y = get_batch(data, batch_size, model.config.block_size, device)
                _, loss = model(x, y)
                assert loss is not None
                values.append(float(loss.item()))
            losses[name] = sum(values) / len(values)
    finally:
        model.train(was_training)
    return losses["train"], losses["val"]


def save_checkpoint(
    path: str | Path,
    model: CharacterLanguageModel,
    tokenizer: Tokenizer,
    step: int,
    train_loss: float,
    val_loss: float,
    preset: str = "1m",
    *,
    optimizer: torch.optim.Optimizer | None = None,
    training: dict[str, Any] | None = None,
    scaler: Any | None = None,
) -> None:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": model_label(preset),
        "model_version": model_version(preset),
        "preset": preset,
        "step": int(step),
        "train_loss": float(train_loss),
        "val_loss": float(val_loss),
        "config": asdict(model.config),
        "tokenizer": tokenizer.to_dict(),
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }
    if isinstance(tokenizer, CharacterTokenizer):
        payload.update(stoi=tokenizer.stoi, itos=tokenizer.itos)
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
        payload["torch_rng_state"] = torch.get_rng_state()
    if scaler is not None:
        payload["grad_scaler_state_dict"] = scaler.state_dict()
    if training is not None:
        payload["training"] = training
    # Kesinti eski kullanılabilir checkpoint'i bozmaz.
    temporary = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, checkpoint_path)


def load_checkpoint(
    path: str | Path, device: torch.device
) -> tuple[CharacterLanguageModel, Tokenizer, dict[str, Any]]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "Bu PyTorch sürümü güvenli torch.load(weights_only=True) seçeneğini "
            "desteklemiyor. requirements.txt içindeki güncel PyTorch sürümünü kurun."
        ) from exc
    except (pickle.UnpicklingError, RuntimeError, EOFError) as exc:
        raise ValueError(
            "Checkpoint güvenli biçimde yüklenemedi. Dosyanın Alaz tarafından "
            "oluşturulduğunu ve bozulmadığını kontrol edin."
        ) from exc

    required = {"model_name", "model_version", "step", "train_loss", "val_loss", "config", "state_dict"}
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ValueError("Checkpoint Alaz biçiminde değil veya gerekli alanları eksik.")
    config = ModelConfig(**payload["config"])
    if "tokenizer" in payload:
        tokenizer = tokenizer_from_dict(payload["tokenizer"])
    elif "itos" in payload and "stoi" in payload:
        tokenizer = CharacterTokenizer(payload["itos"])
    else:
        raise ValueError("Checkpoint tokenizer alanı eksik.")
    if isinstance(tokenizer, CharacterTokenizer) and payload.get("stoi", tokenizer.stoi) != tokenizer.stoi:
        raise ValueError("Checkpoint karakter sözlüğü uyuşmuyor.")
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError("Checkpoint tokenizer ile model vocab_size değeri uyuşmuyor.")
    model = CharacterLanguageModel(config).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, tokenizer, payload


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("pozitif bir tam sayı girin") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("değer sıfırdan büyük olmalı")
    return parsed


def _add_sampling_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prompt", default=None, help="üretimin başlayacağı metin")
    parser.add_argument("--max-new-tokens", type=int, default=300, help="üretilecek token sayısı")
    parser.add_argument("--temperature", type=float, default=1.0, help="örnekleme sıcaklığı (0'dan büyük)")
    parser.add_argument("--top-k", type=_positive_int, default=None, help="örneklemede tutulacak en olası token sayısı")


def train_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Alaz 1M/10M/25M dil modelini eğit")
    parser.add_argument("--data", default="data.txt", help="UTF-8 düz metin korpus yolu")
    parser.add_argument("--data-dir", default=None, help="hazırlanmış tokenizer.json, train.bin, val.bin dizini")
    parser.add_argument("--tokenizer", choices=("char", "bpe"), default=None)
    parser.add_argument("--vocab-size", type=_positive_int, default=8000)
    parser.add_argument("--preset", choices=tuple(PRESETS), default="1m")
    parser.add_argument("--steps", type=_positive_int, default=5000, help="optimizer adımı")
    parser.add_argument("--batch-size", type=_positive_int, default=32, help="batch içindeki dizi sayısı")
    parser.add_argument("--grad-accum", type=_positive_int, default=1, help="gradient biriktirme mikro-batch sayısı")
    parser.add_argument("--context", type=_positive_int, default=None, help="preset context uzunluğunu değiştir")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW öğrenme oranı")
    parser.add_argument("--warmup-steps", type=int, default=None, help="varsayılan: adımların %%5'i, en çok 200")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="gradient norm üst sınırı")
    parser.add_argument("--eval-interval", type=_positive_int, default=500, help="kayıp raporlama aralığı")
    parser.add_argument("--eval-iters", type=_positive_int, default=20, help="her değerlendirmedeki batch sayısı")
    parser.add_argument("--checkpoint-minutes", type=float, default=30.0)
    parser.add_argument("--max-hours", type=float, default=None, help="eğitim döngüsünün duvar saati sınırı")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--compile", action="store_true", help="eğitimde torch.compile ile modeli derle")
    parser.add_argument("--resume", default=None, help="optimizer içeren checkpoint'ten sürdür")
    parser.add_argument("--metrics-out", default=None, help="adım, süre, loss ve throughput JSON çıktısı")
    parser.add_argument("--stop-after-steps", type=_positive_int, default=None, help="takvim değişmeden kısa hız ölçümü için dur")
    parser.add_argument("--seed", type=int, default=1337, help="rastgelelik tohumu")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--out", default=None, help="tek dosyalı checkpoint yolu")
    parser.add_argument("--n-layer", type=_positive_int, default=None)
    parser.add_argument("--n-embd", type=_positive_int, default=None)
    parser.add_argument("--n-head", type=_positive_int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    _add_sampling_arguments(parser)
    args = parser.parse_args(argv)

    try:
        if args.lr <= 0 or not math.isfinite(args.lr):
            raise ValueError("lr sıfırdan büyük ve sonlu olmalı.")
        if args.grad_clip <= 0 or not math.isfinite(args.grad_clip):
            raise ValueError("grad-clip sıfırdan büyük ve sonlu olmalı.")
        if args.checkpoint_minutes <= 0 or not math.isfinite(args.checkpoint_minutes):
            raise ValueError("checkpoint-minutes sıfırdan büyük ve sonlu olmalı.")
        if args.max_hours is not None and (args.max_hours <= 0 or not math.isfinite(args.max_hours)):
            raise ValueError("max-hours sıfırdan büyük ve sonlu olmalı.")
        warmup_steps = args.warmup_steps if args.warmup_steps is not None else min(200, args.steps // 20)
        if warmup_steps < 0:
            raise ValueError("warmup-steps negatif olamaz.")
        args.out = args.out or f"checkpoints/alaz-{args.preset}-v{model_version(args.preset)}.pt"
        if args.max_new_tokens < 0:
            raise ValueError("max-new-tokens negatif olamaz.")
        if args.temperature <= 0 or not math.isfinite(args.temperature):
            raise ValueError("temperature sıfırdan büyük ve sonlu olmalı.")
        data_metadata: dict[str, Any] = {}
        tokenizer_type = args.tokenizer or ("bpe" if args.preset == "25m" else "char")
        if args.data_dir:
            import numpy as np
            directory = Path(args.data_dir)
            tokenizer = tokenizer_from_dict(json.loads((directory / "tokenizer.json").read_text(encoding="utf-8")))
            if args.tokenizer is not None and tokenizer.to_dict()["type"] != args.tokenizer:
                raise ValueError("data-dir tokenizer türü --tokenizer ile uyuşmuyor.")
            train_ids = np.memmap(directory / "train.bin", mode="r", dtype="<u2")
            val_ids = np.memmap(directory / "val.bin", mode="r", dtype="<u2")
            data_metadata = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            suffix = "\nAlaz:" if isinstance(tokenizer, BPETokenizer) else "\nAlaz: "
            prompt = args.prompt if args.prompt is not None else "Kullanıcı: Merhaba" + suffix
        else:
            corpus = read_corpus(args.data)
            if tokenizer_type == "bpe":
                tokenizer = BPETokenizer.from_texts((corpus[i:i + 8192] for i in range(0, min(len(corpus), 8_000_000), 8192)), args.vocab_size)
            else:
                tokenizer = CharacterTokenizer.from_text(corpus)
            prompt = args.prompt if args.prompt is not None else corpus[: min(20, len(corpus))]
        encoded_prompt = tokenizer.encode(prompt)
        if not encoded_prompt:
            raise ValueError("prompt boş olamaz; üretim için en az bir karakter verin.")
        config = preset_config(
            tokenizer.vocab_size, args.preset,
            n_layer=args.n_layer,
            n_embd=args.n_embd,
            n_head=args.n_head,
            block_size=args.context,
            dropout=args.dropout,
        )
        config.validate()
        if not args.data_dir:
            train_ids, val_ids = encode_and_split(corpus, tokenizer, config.block_size)
        if min(len(train_ids), len(val_ids)) < config.block_size + 1:
            raise ValueError("Korpus parçaları en az context+1 token içermeli.")
        device = resolve_device(args.device)
        if args.precision == "fp16" and device.type != "cuda":
            raise ValueError("fp16 yalnızca CUDA cihazlarında desteklenir; MPS/CPU için fp32 veya bf16 kullanın.")
        if args.precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
            print("Uyarı: Bu GPU doğal bf16 desteklemiyor (ör. T4); hız için --precision fp16 önerilir.", flush=True)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)

        train_data, val_data = train_ids, val_ids
        first_step = 1
        prior_seconds = 0.0
        if args.resume:
            raw_model, previous_tokenizer, previous = load_checkpoint(args.resume, device)
            if raw_model.config != config or previous_tokenizer.to_dict() != tokenizer.to_dict():
                raise ValueError("Resume checkpoint mimarisi veya tokenizer eğitim verisiyle uyuşmuyor.")
            first_step = previous["step"] + 1
            prior_seconds = previous.get("training", {}).get("elapsed_seconds", 0.0)
            if first_step > args.steps:
                raise ValueError("steps resume checkpoint adımından büyük olmalı.")
        else:
            raw_model = CharacterLanguageModel(config).to(device)
        tokens_per_step = args.batch_size * args.grad_accum * config.block_size
        actual_parameters = sum(parameter.numel() for parameter in raw_model.parameters())
        target_parameters = {"1m": TARGET_PARAMETERS, "10m": 10_000_000, "25m": 25_000_000}[args.preset]
        difference = actual_parameters - target_parameters
        percent = 100.0 * difference / target_parameters
        print(f"=== {model_label(args.preset)} | {'resume' if args.resume else 'sıfırdan rastgele başlangıç'} ===")
        print(f"Cihaz: {device} | sözlük: {config.vocab_size} {tokenizer.to_dict()['type']} | precision: {args.precision}")
        print(
            f"Parametre: {actual_parameters:,} | hedef: {target_parameters:,} | "
            f"fark: {difference:+,} ({percent:+.2f}%)"
        )
        print(
            f"Mimari: katman={config.n_layer}, genişlik={config.n_embd}, "
            f"head={config.n_head}, context={config.block_size}, dropout={config.dropout}"
        )
        print(
            f"Batch: mikro={args.batch_size} x grad_accum={args.grad_accum} "
            f"({tokens_per_step:,} token/adım) | compile: {'açık' if args.compile else 'kapalı'}"
        )

        optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr)
        use_scaler = args.precision == "fp16" and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda") if use_scaler else None
        if args.resume:
            if "optimizer_state_dict" not in previous:
                raise ValueError("Resume checkpoint optimizer durumu içermiyor.")
            optimizer.load_state_dict(previous["optimizer_state_dict"])
            if scaler is not None and "grad_scaler_state_dict" in previous:
                scaler.load_state_dict(previous["grad_scaler_state_dict"])
            if "torch_rng_state" in previous:
                torch.set_rng_state(previous["torch_rng_state"])

        def precision_context():
            if args.precision == "bf16":
                return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
            if args.precision == "fp16":
                return torch.autocast(device_type="cuda", dtype=torch.float16)
            return nullcontext()

        def evaluate():
            # Sabit örnekler loss ölçümlerini karşılaştırılabilir kılar.
            with torch.random.fork_rng(devices=[]), precision_context():
                torch.manual_seed(args.seed + 1)
                return estimate_loss(raw_model, train_data, val_data, min(args.batch_size, 8), args.eval_iters, device)

        train_loss, val_loss = evaluate()
        print(f"Token: train={len(train_data):,} | val={len(val_data):,}", flush=True)
        print(f"adım {first_step - 1}/{args.steps} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | lr 0 | süre {prior_seconds:.1f} sn", flush=True)
        train_model: nn.Module = raw_model
        if args.compile:
            if device.type != "cuda":
                print("Uyarı: --compile CUDA dışında yavaş olabilir veya sorun çıkarabilir.", flush=True)
            train_model = torch.compile(raw_model)
        started = time.perf_counter()
        last_checkpoint = started
        last_lr = 0.0
        step = first_step - 1

        def training_metadata():
            run_elapsed = max(0.0, time.perf_counter() - started)
            elapsed = run_elapsed + prior_seconds
            run_steps = max(0, step - first_step + 1)
            step_time = (run_elapsed / run_steps) if run_steps > 0 else (elapsed / max(1, step))
            return {
                "parameters": actual_parameters,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "tokens_per_step": tokens_per_step,
                "steps": args.steps,
                "completed_steps": step,
                "elapsed_seconds": elapsed,
                "seconds_per_step": step_time,
                "tokens_per_second": (tokens_per_step / step_time) if step_time > 0 else 0.0,
                "precision": args.precision,
                "compiled": bool(args.compile),
                "train_tokens": len(train_data),
                "val_tokens": len(val_data),
                "lr": last_lr,
                "data": data_metadata,
            }

        def checkpoint():
            save_checkpoint(
                args.out,
                raw_model,
                tokenizer,
                step,
                train_loss,
                val_loss,
                args.preset,
                optimizer=optimizer,
                training=training_metadata(),
                scaler=scaler,
            )

        for step in range(first_step, args.steps + 1):
            raw_model.train()
            lr = learning_rate(step, args.steps, warmup_steps, args.lr)
            last_lr = lr
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                x, y = get_batch(train_data, args.batch_size, config.block_size, device)
                with precision_context():
                    _, loss = train_model(x, y)
                assert loss is not None
                scaled_loss = loss / args.grad_accum
                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            now = time.perf_counter()
            save_due = now - last_checkpoint >= args.checkpoint_minutes * 60
            stop_due = args.max_hours is not None and now - started >= args.max_hours * 3600
            final_step = step == args.steps or stop_due or (args.stop_after_steps is not None and step - first_step + 1 >= args.stop_after_steps)
            if step % args.eval_interval == 0 or save_due or final_step:
                train_loss, val_loss = evaluate()
                print(f"adım {step}/{args.steps} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | lr {lr:.6g} | süre {time.perf_counter() - started + prior_seconds:.1f} sn", flush=True)
            if save_due or final_step:
                checkpoint()
                last_checkpoint = time.perf_counter()
            if final_step:
                break

        metrics = training_metadata() | {"train_loss": train_loss, "val_loss": val_loss, "checkpoint": str(args.out)}
        if args.metrics_out:
            metrics_path = Path(args.metrics_out)
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"Eğitim süresi: {metrics['elapsed_seconds']:.2f} sn | "
            f"adım/sn {1.0 / max(1e-6, metrics['seconds_per_step']):.4f} | "
            f"token/sn {metrics['tokens_per_second']:,.0f}",
            flush=True,
        )
        print(f"Checkpoint kaydedildi: {args.out}", flush=True)
        if args.max_new_tokens == 0:
            return
        prompt_ids = torch.tensor([encoded_prompt], dtype=torch.long, device=device)
        raw_model.eval()
        sample = raw_model.generate(
            prompt_ids,
            args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(f"\n=== {model_label(args.preset)} örneği ===")
        print(tokenizer.decode(sample[0].tolist()))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


def generate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=f"Checkpoint'ten {MODEL_NAME} metin üret")
    parser.add_argument("--checkpoint", default="checkpoints/alaz-1m-v1.pt", help="model checkpoint yolu")
    parser.add_argument("--prompt", required=True, help="üretimin başlayacağı karakter dizisi")
    parser.add_argument("--max-new-tokens", type=int, default=300, help="üretilecek karakter sayısı")
    parser.add_argument("--temperature", type=float, default=1.0, help="örnekleme sıcaklığı (0'dan büyük)")
    parser.add_argument("--top-k", type=_positive_int, default=None, help="örneklemede tutulacak en olası token sayısı")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    args = parser.parse_args(argv)
    try:
        if args.max_new_tokens < 0:
            raise ValueError("max-new-tokens negatif olamaz.")
        if args.temperature <= 0 or not math.isfinite(args.temperature):
            raise ValueError("temperature sıfırdan büyük ve sonlu olmalı.")
        if not args.prompt:
            raise ValueError("prompt boş olamaz; üretim için en az bir karakter verin.")
        device = resolve_device(args.device)
        model, tokenizer, metadata = load_checkpoint(args.checkpoint, device)
        prompt = args.prompt
        # Byte-level BPE'de baştaki boşluk sonraki sözcük token'ına dahildir.
        # Tokenizer'ın kayıpsız encode/decode davranışını değiştirmeden rol girişini düzelt.
        if isinstance(tokenizer, BPETokenizer) and prompt.endswith("\nAlaz: "):
            prompt = prompt.rstrip(" ")
        prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
        result = model.generate(
            prompt_ids,
            args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(f"=== {metadata['model_name']} üretimi ===")
        print(tokenizer.decode(result[0].tolist()))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
