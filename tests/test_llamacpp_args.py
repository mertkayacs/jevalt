"""Test LlamaCppBackend runtime settings with a fake llama_cpp module."""

import ctypes
import sys
import types

import pytest


class FakeMparams:
    def __init__(self, *, with_load_mode=True, with_use_extra_bufts=True):
        self.n_gpu_layers = 0
        self.load_mode = -1  # LLAMA_LOAD_MODE_AUTO
        self.use_extra_bufts = True
        if not with_load_mode:
            del self.load_mode
        if not with_use_extra_bufts:
            del self.use_extra_bufts


class FakeCparams:
    n_ctx = 0
    n_batch = 0
    n_ubatch = 0
    n_threads = 0
    n_threads_batch = 0


def make_fake_llama_cpp(*, with_load_mode=True, with_use_extra_bufts=True):
    mod = types.ModuleType("llama_cpp")
    mod.LLAMA_LOAD_MODE_AUTO = -1
    mod.LLAMA_LOAD_MODE_NONE = 0
    mod.LLAMA_LOAD_MODE_MMAP = 1
    mod.LLAMA_LOAD_MODE_MLOCK = 2
    mod.LLAMA_LOAD_MODE_MMAP_MLOCK = 3
    mod.LLAMA_LOAD_MODE_DIRECT_IO = 4

    captured = {}

    def llama_model_default_params():
        m = FakeMparams(with_load_mode=with_load_mode, with_use_extra_bufts=with_use_extra_bufts)
        captured["mparams"] = m
        return m

    mod.llama_token = ctypes.c_int
    mod.llama_backend_init = lambda: None
    mod.llama_model_default_params = llama_model_default_params
    mod.llama_model_load_from_file = lambda path, mparams: 1
    mod.llama_context_default_params = lambda: FakeCparams()

    def llama_init_from_model(model, cparams):
        captured["cparams"] = cparams
        return 1

    mod.llama_init_from_model = llama_init_from_model
    mod.llama_model_get_vocab = lambda model: 1
    mod.llama_vocab_n_tokens = lambda vocab: 128
    mod.llama_tokenize = lambda vocab, data, n, buf, cap, add_special, parse_special: 1
    mod.llama_batch_init = lambda n_tokens, embd, seq: types.SimpleNamespace(
        n_tokens=0, token=(ctypes.c_int * 64)(), pos=(ctypes.c_int * 64)(),
        n_seq_id=(ctypes.c_int * 64)(), seq_id=(ctypes.POINTER(ctypes.c_int) * 64)(),
        logits=(ctypes.c_float * 64)(),
    )
    mod.llama_batch_free = lambda b: None
    mod.llama_decode = lambda ctx, batch: 0
    mod.llama_get_logits_ith = lambda ctx, i: (ctypes.c_float * 128)()
    mod.llama_token_to_piece = lambda vocab, token, buf, n, l, t: 1
    mod.llama_memory_clear = lambda mem, clear: None
    mod.llama_get_memory = lambda ctx: None

    return mod, captured


@pytest.fixture
def fake_llama(monkeypatch):
    mod, captured = make_fake_llama_cpp()
    monkeypatch.setitem(sys.modules, "llama_cpp", mod)
    return captured


@pytest.fixture
def fake_llama_no_attrs(monkeypatch):
    mod, captured = make_fake_llama_cpp(with_load_mode=False, with_use_extra_bufts=False)
    monkeypatch.setitem(sys.modules, "llama_cpp", mod)
    return captured


def test_batch_size_and_gpu_layers(fake_llama):
    from jevalt.backends.llamacpp import LlamaCppBackend

    LlamaCppBackend("/fake.gguf", n_batch=128, n_gpu_layers=8)
    assert fake_llama["cparams"].n_batch == 128
    assert fake_llama["cparams"].n_ubatch == 128
    assert fake_llama["mparams"].n_gpu_layers == 8


def test_null_context_stops_construction(fake_llama, monkeypatch):
    from jevalt.backends.llamacpp import LlamaCppBackend

    mod = sys.modules["llama_cpp"]
    calls = []
    monkeypatch.setattr(mod, "llama_init_from_model", lambda model, cparams: None)
    monkeypatch.setattr(mod, "llama_model_get_vocab", calls.append)
    with pytest.raises(RuntimeError, match="context creation failed"):
        LlamaCppBackend("/fake.gguf")
    assert not calls


def test_mmap_false_sets_none(fake_llama):
    from jevalt.backends.llamacpp import LlamaCppBackend

    LlamaCppBackend("/fake.gguf", mmap=False)
    m = fake_llama["mparams"]
    assert m.load_mode == 0  # LLAMA_LOAD_MODE_NONE


def test_mmap_true_sets_mmap(fake_llama):
    from jevalt.backends.llamacpp import LlamaCppBackend

    LlamaCppBackend("/fake.gguf", mmap=True)
    m = fake_llama["mparams"]
    assert m.load_mode == 1  # LLAMA_LOAD_MODE_MMAP


def test_mmap_default_is_false(fake_llama):
    from jevalt.backends.llamacpp import LlamaCppBackend

    LlamaCppBackend("/fake.gguf")
    m = fake_llama["mparams"]
    assert m.load_mode == 0  # LLAMA_LOAD_MODE_NONE is the default now


def test_repack_false_disables(fake_llama):
    from jevalt.backends.llamacpp import LlamaCppBackend

    LlamaCppBackend("/fake.gguf", repack=False)
    m = fake_llama["mparams"]
    assert m.use_extra_bufts is False


def test_repack_true_keeps_default(fake_llama):
    from jevalt.backends.llamacpp import LlamaCppBackend

    LlamaCppBackend("/fake.gguf", repack=True)
    m = fake_llama["mparams"]
    assert m.use_extra_bufts is True


def test_missing_attrs_still_loads(fake_llama_no_attrs):
    from jevalt.backends.llamacpp import LlamaCppBackend

    backend = LlamaCppBackend("/fake.gguf", mmap=False, repack=False)
    m = fake_llama_no_attrs["mparams"]
    assert not hasattr(m, "load_mode")
    assert not hasattr(m, "use_extra_bufts")
    assert backend.model == 1


@pytest.mark.parametrize(("text", "sizes"), [(b"", [64]), (b" the", [64]), (b"x" * 64, [64]), (bytes(range(80)), [64, 80])])
def test_piece_retries_with_the_size_llama_cpp_asks_for(fake_llama, monkeypatch, text, sizes):
    from jevalt.backends.llamacpp import LlamaCppBackend

    calls = []

    def token_to_piece(vocab, token, buf, n, lstrip, special):
        calls.append(n)
        if len(text) > n:
            return -len(text)
        ctypes.memmove(buf, text, len(text))
        return len(text)

    monkeypatch.setattr(sys.modules["llama_cpp"], "llama_token_to_piece", token_to_piece)
    assert LlamaCppBackend("/fake.gguf").piece(7) == text
    assert calls == sizes


def reasoning_backend(monkeypatch, *, prefix_tokens, n_ctx, n_batch=4, answers=()):
    """A backend whose prefix has `prefix_tokens` tokens; returns it with the list of decoded positions.

    The model picks the tokens in `answers` one by one, then token 5 forever. Token 1 is a stop token.
    """
    from jevalt.backends.llamacpp import LlamaCppBackend

    mod = sys.modules["llama_cpp"]
    decoded = []
    picks = iter(answers)

    def batch_init(n_tokens, embd, seq):
        return types.SimpleNamespace(
            n_tokens=0, token=[0] * n_tokens, pos=[0] * n_tokens, n_seq_id=[0] * n_tokens,
            seq_id=[[0] for _ in range(n_tokens)], logits=[False] * n_tokens,
        )

    def decode(ctx, batch):
        positions = batch.pos[: batch.n_tokens]
        decoded.extend(positions)
        return 0 if max(positions) < n_ctx else 1

    def get_logits(ctx, i):
        logits = (ctypes.c_float * 128)()
        logits[next(picks, 5)] = 1.0
        return logits

    monkeypatch.setattr(mod, "llama_batch_init", batch_init)
    monkeypatch.setattr(mod, "llama_decode", decode)
    monkeypatch.setattr(mod, "llama_get_logits_ith", get_logits)
    backend = LlamaCppBackend("/fake.gguf", n_ctx=n_ctx, n_batch=n_batch)
    backend.stop = {1}
    monkeypatch.setattr(backend, "tokenize", lambda text: [9] * prefix_tokens)
    monkeypatch.setattr(backend, "piece", lambda token: b"x")
    return backend, decoded


def test_reasoning_prefix_above_n_ctx_is_refused_before_decoding(fake_llama, monkeypatch):
    backend, decoded = reasoning_backend(monkeypatch, prefix_tokens=11, n_ctx=10)
    with pytest.raises(ValueError, match="11 tokens, above n_ctx=10"):
        backend.continue_reasoning("prefix", 4)
    assert decoded == []


@pytest.mark.parametrize(
    ("prefix_tokens", "max_tokens", "generated"),
    [(10, 4, 0), (9, 4, 1), (7, 4, 3), (6, 4, 4), (3, 4, 4), (3, 0, 0)],
)
def test_reasoning_stays_inside_the_context(fake_llama, monkeypatch, prefix_tokens, max_tokens, generated):
    backend, decoded = reasoning_backend(monkeypatch, prefix_tokens=prefix_tokens, n_ctx=10)
    assert backend.continue_reasoning("prefix", max_tokens) == "x" * generated
    assert decoded == list(range(prefix_tokens + generated))


def test_reasoning_still_ends_at_a_stop_token(fake_llama, monkeypatch):
    backend, decoded = reasoning_backend(monkeypatch, prefix_tokens=3, n_ctx=10, answers=[5, 5, 1])
    assert backend.continue_reasoning("prefix", 6) == "xx"
    assert decoded == list(range(5))
