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
