"""Tests for `HFBackend` with fake torch, transformers, model, and tokenizer objects."""

import contextlib
import re
import sys
import types

import numpy as np
import pytest

from jevalt.backends.hf import HFBackend
from jevalt.format import DECISION_TOKEN, Compiled, Field

VOCAB = {
    "<unk>": 0, DECISION_TOKEN: 1, "</think>": 2, "<|im_end|>": 3, "A": 4, "B": 5, "C": 6,
    "prompt": 7, "first": 8, "second": 9, "third": 10, "think": 11, "step": 12, "extra": 13,
}


class FakeTensor(np.ndarray):
    device = "cpu"

    def to(self, device):
        return self

    def float(self):
        return self.astype(np.float32)

    def nonzero(self):
        return np.argwhere(np.asarray(self)).view(FakeTensor)


def make_tensor(data, device=None, dtype=np.int64):
    return np.asarray(data, dtype=dtype).view(FakeTensor)


class FakeTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.unk_token_id = vocab["<unk>"]
        self._id_to_token = {idx: tok for tok, idx in vocab.items()}
        self._pattern = re.compile("|".join(re.escape(t) for t in sorted(vocab, key=len, reverse=True)) + r"|\S+")

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token, self.unk_token_id)

    def encode(self, text, add_special_tokens=False):
        return [self.vocab.get(piece, self.unk_token_id) for piece in self._pattern.findall(text)]

    def decode(self, token_ids, skip_special_tokens=False):
        return " ".join(self._id_to_token[i] for i in np.asarray(token_ids).tolist())

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        assert return_tensors == "pt"
        return {"input_ids": make_tensor([self.encode(text, add_special_tokens=add_special_tokens)])}


class FakeModel:
    def __init__(self, vocab_size, continuation=()):
        self.vocab_size = vocab_size
        self.continuation = list(continuation)
        self.generate_calls = []

    def __call__(self, input_ids, use_cache=False, logits_to_keep=None):
        assert use_cache is False
        kept = np.asarray(logits_to_keep, dtype=np.int64)
        values = kept[:, None] * 100.0 + np.arange(self.vocab_size, dtype=np.float32)[None, :]
        return types.SimpleNamespace(logits=make_tensor(values[None, :, :], dtype=np.float32))

    def generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        return make_tensor([kwargs["input_ids"][0].tolist() + self.continuation])


@pytest.fixture(autouse=True)
def fake_deps(monkeypatch):
    """Install minimal fake `torch` and `transformers` modules for each test."""
    def forbid(*args, **kwargs):
        pytest.fail("from_pretrained must not be called")

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        inference_mode=contextlib.nullcontext,
        tensor=make_tensor,
    )
    fake_transformers = types.SimpleNamespace(
        AutoConfig=types.SimpleNamespace(from_pretrained=forbid),
        AutoTokenizer=types.SimpleNamespace(from_pretrained=forbid),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)


def _backend(continuation=(), vocab=VOCAB):
    model = FakeModel(len(vocab), continuation=continuation)
    return HFBackend("fake", model=model, tokenizer=FakeTokenizer(vocab)), model


def test_field_logits_uses_token_before_each_marker_in_symbol_order():
    backend, _ = _backend()
    compiled = Compiled(
        messages=[],
        fields=(
            Field("f1", "choice", ("c", "a"), ("C", "A")),
            Field("f2", "choice", ("b", "a", "c"), ("B", "A", "C")),
            Field("f3", "noul", ("no", "yes"), ("A", "B")),
        ),
    )
    rows = backend.field_logits("prompt first <decision> second <decision> prompt third <decision>", compiled)
    # Marker positions are 2, 4, 7 so logits come from positions 1, 3, 6; symbol ids are A=4, B=5, C=6.
    assert rows == [[106.0, 104.0], [305.0, 304.0, 306.0], [604.0, 605.0]]


def test_missing_decision_marker_raises():
    backend, _ = _backend()
    fields = (Field("f1", "choice", ("a", "b"), ("A", "B")), Field("f2", "noul", ("n", "y"), ("A", "B")))
    with pytest.raises(ValueError, match="decision marker count"):
        backend.field_logits("first <decision> second", Compiled(messages=[], fields=fields))


def test_multi_token_answer_symbol_raises():
    backend, _ = _backend()
    compiled = Compiled(messages=[], fields=(Field("f1", "choice", ("x",), ("AB",)),))
    with pytest.raises(ValueError, match="not a single token"):
        backend.field_logits("first <decision>", compiled)


def test_continue_reasoning_forwards_max_tokens_and_both_stop_ids():
    backend, model = _backend(continuation=[VOCAB["think"], VOCAB["</think>"]])
    backend.continue_reasoning("prompt first", max_tokens=17)
    assert len(model.generate_calls) == 1
    call = model.generate_calls[0]
    assert call["max_new_tokens"] == 17
    assert call["eos_token_id"] == [VOCAB["</think>"], VOCAB["<|im_end|>"]]


@pytest.mark.parametrize("stop", ["</think>", "<|im_end|>"])
def test_continue_reasoning_stops_before_end_marker_and_excludes_prompt(stop):
    backend, _ = _backend(continuation=[VOCAB["think"], VOCAB["step"], VOCAB[stop], VOCAB["extra"]])
    assert backend.continue_reasoning("prompt first", max_tokens=8) == "think step "


def test_tokenizer_without_decision_token_raises():
    vocab = {k: v for k, v in VOCAB.items() if k != DECISION_TOKEN}
    with pytest.raises(ValueError, match="no <decision> token"):
        _backend(vocab=vocab)
