"""`jevalt serve` and `jevalt ask`."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

DEFAULT_REPO = "eschatialabs/Deem-4B-GGUF"
DEFAULT_HF_REPO = "eschatialabs/Deem-4B"
DEFAULT_FILE = "Deem-4B-Q4_K_M.gguf"


DEFAULT_MAX_REASONING_TOKENS = 256
DEFAULT_BATCH_SIZE = 512
DEFAULT_GPU_LAYERS = 0


def nonnegative_int(value: str) -> int:
    message = f"expected a non-negative whole number, got {value!r}"
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(message) from None
    if number < 0:
        raise argparse.ArgumentTypeError(message)
    return number


def positive_int(value: str) -> int:
    """argparse type: a whole number of at least 1, refused while the arguments are parsed."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive whole number, got {value!r}") from None
    if number < 1:
        raise argparse.ArgumentTypeError(f"expected a positive whole number, got {value!r}")
    return number


def tcp_port(value: str) -> int:
    """argparse type: a TCP port from 1 to 65535, refused while the arguments are parsed."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a port from 1 to 65535, got {value!r}") from None
    if not 1 <= number <= 65535:
        raise argparse.ArgumentTypeError(f"expected a port from 1 to 65535, got {value!r}")
    return number


def model_name(value: str) -> str:
    """argparse type: a name with something in it, refused while the arguments are parsed."""
    if not value.strip():
        raise argparse.ArgumentTypeError("expected a name, got an empty value")
    return value


def load_engine(args):
    from .engine import DecisionEngine

    calibration = {}
    if args.calibration:
        try:
            with open(args.calibration) as fh:
                calibration = json.load(fh)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"jevalt: cannot read calibration file {args.calibration}: {exc}") from None
        if not isinstance(calibration, dict):
            raise SystemExit(f"jevalt: calibration file {args.calibration} must hold a JSON object")
        if problem := _calibration_problem(calibration):
            print(f"jevalt: calibration file {args.calibration}: {problem}", file=sys.stderr)
            raise SystemExit(2)
    # --model has no argparse default, so "not given" can be told from "given".
    repo = args.model or (DEFAULT_HF_REPO if args.backend == "hf" else DEFAULT_REPO)
    revision = getattr(args, "revision", None)
    local_file = args.backend == "gguf" and os.path.exists(args.file)
    if args.backend == "gguf":
        from .backends.llamacpp import LlamaCppBackend

        if local_file:
            path = args.file
        else:
            from huggingface_hub import hf_hub_download

            try:
                path = hf_hub_download(repo, args.file, revision=revision)
            except Exception as exc:  # noqa: BLE001, any Hub or network failure ends in one line, not a traceback
                print(f"jevalt: cannot download {args.file} from {repo}: {_one_line(exc)}", file=sys.stderr)
                raise SystemExit(2) from None
        backend = LlamaCppBackend(
            path,
            n_ctx=args.ctx,
            n_threads=args.threads,
            n_batch=getattr(args, "batch_size", DEFAULT_BATCH_SIZE),
            n_gpu_layers=getattr(args, "gpu_layers", DEFAULT_GPU_LAYERS),
            mmap=bool(args.mmap),
            repack=not args.no_repack,
        )
    else:
        from .backends.hf import HFBackend

        backend = HFBackend(repo, device=args.device, revision=revision)
    if not args.calibration:
        if local_file and args.model is None:
            # A local file says nothing about which repo it came from, so the default
            # repo's temperatures would be another model's.
            print(
                f"local file {args.file} with no --calibration or --model; probabilities are uncalibrated. "
                "Pass --calibration PATH, or --model REPO to use that repo's calibration.json.",
                file=sys.stderr,
            )
        else:
            try:
                from huggingface_hub import hf_hub_download

                with open(hf_hub_download(repo, "calibration.json", revision=revision)) as fh:
                    calibration = json.load(fh)
                problem = _calibration_problem(calibration)
            except Exception as exc:  # noqa: BLE001, a checkpoint without calibration still works (T=1)
                problem = _one_line(exc)
            if problem:
                calibration = {}
                print(
                    f"cannot use calibration.json from {repo}: {problem}; probabilities are uncalibrated",
                    file=sys.stderr,
                )
    # getattr: a Namespace built by a caller without the flag keeps the derived name.
    if reported := getattr(args, "model_name", None):
        name = reported
    elif local_file and args.model is None:
        name = os.path.basename(args.file).removesuffix(".gguf")
    else:
        name = repo.split("/")[-1].removesuffix("-GGUF")
    # getattr: a Namespace built by a caller without the flag keeps the engine's default.
    max_reasoning_tokens = getattr(args, "max_reasoning_tokens", DEFAULT_MAX_REASONING_TOKENS)
    return DecisionEngine(backend, model=name, calibration=calibration, max_reasoning_tokens=max_reasoning_tokens)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) <= sys.float_info.max


def _is_level(key: str) -> bool:
    """Whether the engine finds the key again after reading it as a number: "0.9" yes, "0.90" no."""
    try:
        return str(float(key)) == key
    except ValueError:
        return False


def _calibration_problem(calibration) -> str | None:
    """What is wrong with the fields the engine reads from a calibration file, or None."""
    if not isinstance(calibration, dict):
        return "must hold a JSON object"
    tables = {name: calibration[name] for name in ("temperatures", "auto_threshold") if name in calibration}
    conformal = calibration.get("conformal", {})
    if not isinstance(conformal, dict):
        return "conformal must be an object"
    tables.update({f"conformal.{group}": table for group, table in conformal.items()})
    for name, table in tables.items():
        if not isinstance(table, dict):
            return f"{name} must be an object"
        for key, value in table.items():
            if name.startswith("conformal.") and not _is_level(key):
                return f"{name}: {key!r} must be a coverage level such as '0.9'"
            if not _is_number(value):
                return f"{name}.{key} must be a number"
    return None


def _one_line(exc: Exception) -> str:
    """The exception's message on one line (Hub errors span several), or its type when it has none."""
    return " ".join(str(exc).split()) or type(exc).__name__


def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def require_extras(args) -> None:
    """Stop with one line and code 2 before the model loads if an optional extra is missing."""
    needs = [("serve", ("fastapi", "uvicorn"))] if args.cmd == "serve" else []
    if args.backend == "gguf":
        gguf = ("numpy", "llama_cpp") if os.path.exists(args.file) else ("numpy", "llama_cpp", "huggingface_hub")
        needs.append(("gguf", gguf))
    else:
        needs.append(("hf", ("torch", "transformers")))
    missing, extras = [], []
    for extra, modules in needs:
        if absent := [m for m in modules if not _installed(m)]:
            extras.append(extra)
            missing.extend(absent)
    if missing:
        spec = ",".join(extras)
        cmd = f'pip install "jevalt[{spec}] @ git+https://github.com/mertkayacs/jevalt"'
        print(f'jevalt: missing {", ".join(missing)}; install with: {cmd}', file=sys.stderr)
        raise SystemExit(2)


def read_request(arg: str) -> dict:
    """The `ask` request as a dict: `-` is stdin, an existing path is read, anything else is the JSON itself.

    Exits with one line and code 2 when the request cannot be read or is not a JSON object."""

    def stop(message: str):
        print(f"jevalt: {message}", file=sys.stderr)
        raise SystemExit(2)

    if arg == "-":
        source, raw = "stdin", sys.stdin.read()
    elif os.path.exists(arg):
        source = arg
        try:
            with open(arg, encoding="utf-8") as fh:
                raw = fh.read()
        except (OSError, UnicodeDecodeError) as exc:
            stop(f"cannot read request file {arg}: {exc}")
    elif arg.lstrip()[:1] in ("{", "["):
        source, raw = "the request argument", arg
    else:
        stop(f"request file not found: {arg} (pass a path, the JSON itself, or - for stdin)")
    try:
        request = json.loads(raw)
    except ValueError as exc:
        stop(f"invalid JSON in {source}: {exc}")
    if not isinstance(request, dict):
        stop(f"the request in {source} must be a JSON object, got {type(request).__name__}")
    return request


def open_jsonl(arg: str):
    """The `--jsonl` input as a stream of lines: `-` is stdin, anything else a file.

    Exits with one line and code 2 when the file cannot be opened, before the model loads."""
    if arg == "-":
        return sys.stdin
    try:
        return open(arg, encoding="utf-8")
    except OSError as exc:
        print(f"jevalt: cannot read JSON Lines file {arg}: {exc}", file=sys.stderr)
        raise SystemExit(2) from None


def ask_jsonl(engine, lines) -> None:
    """Answer one request per non-empty line and print one compact JSON response per request, in order.

    A line that cannot be answered stops the batch with its one-based line number, one line on stderr
    and code 2; the responses to the lines before it are already printed."""

    def stop(number: int, message: str):
        print(f"jevalt: line {number}: {message}", file=sys.stderr)
        raise SystemExit(2)

    try:
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                request = json.loads(line)
            except ValueError as exc:
                stop(number, f"invalid JSON: {exc}")
            if not isinstance(request, dict):
                stop(number, f"the request must be a JSON object, got {type(request).__name__}")
            try:
                response = engine.predict(request)
            except ValueError as exc:  # what the server answers with a 422
                stop(number, f"invalid request: {exc}")
            print(json.dumps(response, ensure_ascii=False, separators=(",", ":")), flush=True)
    except UnicodeDecodeError as exc:
        print(f"jevalt: the JSON Lines input is not UTF-8: {exc}", file=sys.stderr)
        raise SystemExit(2) from None


def main(argv=None):
    parser = argparse.ArgumentParser(prog="jevalt", description="Local decision models with the Jev contract.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("serve", "ask"):
        s = sub.add_parser(name)
        s.add_argument("--backend", choices=["gguf", "hf"], default="gguf")
        s.add_argument(
            "--model",
            default=None,
            help=f"Hub repo (defaults to {DEFAULT_REPO} for gguf and {DEFAULT_HF_REPO} for hf)",
        )
        s.add_argument(
            "--model-name", type=model_name, default=None, metavar="NAME",
            help="model name to report in responses (default: taken from the file or repo name)",
        )
        s.add_argument("--file", default=DEFAULT_FILE, help="GGUF file name in the repo, or a local path")
        s.add_argument("--revision", default=None, metavar="REV", help="Hub branch, tag or commit to download from")
        s.add_argument("--calibration", default=None, metavar="PATH", help="local calibration.json to use instead of the repo's")
        s.add_argument("--ctx", type=int, default=8192)
        s.add_argument("--threads", type=int, default=None)
        s.add_argument(
            "--batch-size", type=positive_int, default=DEFAULT_BATCH_SIZE, metavar="N",
            help="maximum tokens per GGUF batch (at least 1, default %(default)s)",
        )
        s.add_argument(
            "--gpu-layers", type=nonnegative_int, default=DEFAULT_GPU_LAYERS, metavar="N",
            help="GGUF layers to offload to the GPU (default %(default)s for CPU only)",
        )
        s.add_argument("--device", default=None)
        s.add_argument("--mmap", action="store_true", help="memory-map the GGUF file (lower disk I/O, higher peak RAM on Q4_K_M)")
        s.add_argument("--no-repack", action="store_true", help="disable weight repacking (saves RAM)")
        s.add_argument(
            "--max-reasoning-tokens",
            type=positive_int,
            default=DEFAULT_MAX_REASONING_TOKENS,
            metavar="N",
            help=f"longest reasoning trace, in tokens (default {DEFAULT_MAX_REASONING_TOKENS})",
        )
        if name == "serve":
            s.add_argument("--host", default="127.0.0.1")
            s.add_argument("--port", type=tcp_port, default=8000)
        else:
            s.add_argument("request", nargs="?", help="JSON request, a path to one, or - for stdin")
            s.add_argument(
                "--compact",
                action="store_true",
                help="print the single response as one compact JSON line",
            )
            s.add_argument(
                "--output",
                metavar="PATH",
                help="write the single response as UTF-8 JSON to PATH instead of stdout",
            )
            s.add_argument(
                "--jsonl",
                metavar="FILE",
                help="answer many requests with one model load: one JSON request per line of FILE (- for stdin), "
                "one compact JSON response per line of output",
            )
    args = parser.parse_args(argv)
    request = lines = None
    if args.cmd == "ask":
        if (args.request is None) == (args.jsonl is None):
            parser.error("ask takes one request, or --jsonl FILE for many, not both and not neither")
        if args.output is not None:
            if args.jsonl is not None:
                parser.error("--output takes the response to one request, so it cannot be used with --jsonl")
            folder = os.path.dirname(args.output) or "."
            if not os.path.isdir(folder) or os.path.isdir(args.output or "."):
                why = "it is a folder" if os.path.isdir(folder) else f"the folder {folder} does not exist"
                print(f"jevalt: cannot write {args.output or '.'}: {why}", file=sys.stderr)
                raise SystemExit(2)
        # Read the request, or open the batch, first: loading the model can mean a 2.7 GB download.
        if args.jsonl is None:
            request = read_request(args.request)
        else:
            lines = open_jsonl(args.jsonl)
    require_extras(args)
    engine = load_engine(args)
    if args.cmd == "serve":
        import uvicorn

        from .server import create_app

        uvicorn.run(create_app(engine), host=args.host, port=args.port)
    elif lines is not None:
        try:
            ask_jsonl(engine, lines)
        finally:
            if lines is not sys.stdin:
                lines.close()
    else:
        try:
            response = engine.predict(request)
        except ValueError as exc:  # what the server answers with a 422
            print(f"jevalt: invalid request: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        layout = {"separators": (",", ":")} if args.compact else {"indent": 2}
        text = json.dumps(response, ensure_ascii=False, **layout)
        if args.output is None:
            print(text)
            return
        try:
            with open(args.output, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text + "\n")
        except OSError as exc:
            print(f"jevalt: cannot write {args.output}: {_one_line(exc)}", file=sys.stderr)
            raise SystemExit(2) from None


if __name__ == "__main__":
    main()
