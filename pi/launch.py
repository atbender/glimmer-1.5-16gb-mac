"""One private local server for a Pi session. No edits to global agent settings."""

import argparse
import json
import os
from pathlib import Path
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parent.parent
MODEL = "glimmer-mini"
SYSTEM = "You are a concise local coding assistant. Use the provided tools to inspect requested files. Only report findings grounded in tool output. Never invent data."


@contextmanager
def endpoint(port, host, remote, key):
    cmd = [".venv/bin/python", "-Bu", "exl/serve.py", "--pipe", "--port", str(port)]
    if host:
        if not remote:
            raise SystemExit("Pass --remote-dir with the path on the mini.")
        cmd = [
            "ssh",
            "-T",
            "-o",
            "ExitOnForwardFailure=yes",
            "-L",
            f"127.0.0.1:{port}:127.0.0.1:{port}",
            "--",
            host,
            "cd " + shlex.quote(remote) + " && " + shlex.join(cmd),
        ]
    server = subprocess.Popen(
        cmd,
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        server.stdin.write(key + "\n")
        server.stdin.flush()
        print("Loading Glimmer on the mini…", file=sys.stderr)
        if server.stdout.readline().strip() != f"ready {port}":
            raise SystemExit(
                "The local server did not start. Check the model files, memory and port."
            )
        yield
    finally:
        server.stdin.close()
        try:
            server.wait(timeout=12)
        except subprocess.TimeoutExpired:
            server.terminate()
            server.wait()


def agent(directory, port):
    config = {
        "providers": {
            "mini": {
                "api": "openai-completions",
                "apiKey": "$GLIMMER_KEY",
                "baseUrl": f"http://127.0.0.1:{port}/v1",
                "models": [
                    {
                        "id": MODEL,
                        "name": "Glimmer 1.5 30B",
                        "contextWindow": 16384,
                        "maxTokens": 1024,
                        "input": ["text"],
                        "reasoning": False,
                        "compat": {
                            "supportsStore": False,
                            "supportsDeveloperRole": False,
                            "supportsReasoningEffort": False,
                            "maxTokensField": "max_tokens",
                        },
                    }
                ],
            }
        }
    }
    directory.mkdir(exist_ok=True)
    (directory / "models.json").write_text(json.dumps(config))
    (directory / "settings.json").write_text(
        json.dumps({"compaction": {"enabled": False}, "retry": {"enabled": False}})
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", help="Optional SSH alias for the mini")
    ap.add_argument(
        "--remote-dir", help="Repository path on the mini, relative to home or absolute"
    )
    ap.add_argument("--port", type=int, default=19176)
    ap.add_argument(
        "--write", action="store_true", help="Enable the write tool in addition to read"
    )
    ap.add_argument(
        "--demo",
        action="store_true",
        help="Run two independent jobs against disposable synthetic data",
    )
    ap.add_argument("-p", "--prompt")
    args = ap.parse_args()
    if not 1024 <= args.port <= 65535:
        ap.error("Invalid port")
    if args.demo and args.prompt:
        ap.error("Use --demo or -p")
    pi = ROOT / "pi/node_modules/.bin/pi"
    if not pi.exists():
        ap.error("Run npm ci --ignore-scripts --prefix pi first")
    key = secrets.token_urlsafe(32)
    with tempfile.TemporaryDirectory(prefix="glimmer-") as tmp:
        cfg = Path(tmp) / "agent"
        agent(cfg, args.port)
        env = dict(
            os.environ, GLIMMER_KEY=key, PI_CODING_AGENT_DIR=str(cfg), PI_OFFLINE="1"
        )
        tools = "read,write" if args.demo or args.write else "read"
        cmd = [
            str(pi),
            "--offline",
            "--no-extensions",
            "--no-mcp",
            "--no-skills",
            "--no-context-files",
            "--no-prompt-templates",
            "--no-session",
            "--provider",
            "mini",
            "--model",
            MODEL,
            "--system-prompt",
            SYSTEM,
            "--tools",
            tools,
        ]
        with endpoint(args.port, args.host, args.remote_dir, key):
            if not args.demo:
                return subprocess.call(
                    cmd + (["-p", args.prompt] if args.prompt else []), env=env
                )
            folder = Path(tmp) / "demo"
            shutil.copytree(ROOT / "pi/demo", folder)
            import time

            for name in ("triage", "coding"):
                start = time.monotonic()
                print("Running", name, flush=True)
                prompt = (folder / (name + ".txt")).read_text().strip()
                subprocess.run(cmd + ["-p", prompt], env=env, cwd=folder, check=True)
                print(f"{name} · {time.monotonic() - start:.1f}s")
                if name == "triage":
                    report = json.loads((folder / "triage.json").read_text())
                    expected = [
                        dict(service="billing", outcome="recovered", error="NET-502"),
                        dict(service="search", outcome="rolled_back", error="HTTP-529"),
                        dict(service="sync", outcome="healthy", error=None),
                    ]
                    if report != expected:
                        raise SystemExit("Unexpected report")
                    print("All three records correct", flush=True)
                else:
                    # Display as escaped text only. Never execute generated code here.
                    print(json.dumps((folder / "fixed.py").read_text()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
