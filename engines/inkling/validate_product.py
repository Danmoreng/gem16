"""Run the real single-slot Inkling CLI and loopback server against the native ID runner."""
import argparse
import http.client
import json
from pathlib import Path
import socket
import subprocess
import time

from .run_text import tokenizer


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(port, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    conn.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body),
                 {"Content-Type": "application/json"})
    return conn, conn.getresponse()


def read_json(port, path, body=None, status=200):
    conn, resp = request(port, path, body)
    try:
        data = json.loads(resp.read())
        assert resp.status == status and resp.getheader("X-Request-Id"), (resp.status, data)
        return data
    finally:
        conn.close()


def parts(tok, ids):
    chunks = {"content": [], "reasoning_content": []}
    channel = None
    for token in ids:
        if token >= 199998:
            channel = {200004: "content", 200008: "reasoning_content"}.get(token)
        else:
            assert channel, token
            chunks[channel].append(token)
    return {k: tok.decode(v) for k, v in chunks.items()}


def test(args):
    root, bins = args.checkpoint, args.bin_dir
    profile = ["--profile", "inkling2-mini-k3", "--model", str(root), "--max-context", "768"]
    if args.tensor_prefill:
        profile.append("--tensor-prefill")
    if args.direct_k3_decode:
        profile.append("--direct-k3-decode")
    prompt = "Reply with just the result of 2 + 2."
    cli = [bins/"gem16-chat", *profile, "--message", prompt, "--reasoning-effort", "none", "--json"]
    ids = json.loads(subprocess.check_output([*cli, "--render-only"]))["prompt_token_ids"]
    tok = tokenizer(root)
    assert ids == tok.encode("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                             "<|message_user|><|content_text|>" + prompt + "<|end_message|>",
                             add_special_tokens=False).ids
    limit = 384
    generated = subprocess.check_output([args.runner, "generate", root, "768", str(limit), "-",
                                         *(["--tensor-prefill"] if args.tensor_prefill else []),
                                         *(["--direct-k3-decode"] if args.direct_k3_decode else [])],
                                        text=True, input=" ".join(map(str, ids)))
    expected_ids = [int(line) for line in generated.splitlines()]
    assert expected_ids[-1] == 200006, "short chat did not reach native EOS"
    expected = parts(tok, expected_ids)
    result = json.loads(subprocess.check_output([*cli, "--greedy", "--max-tokens", str(limit)]))
    assert all(result[k] == v for k, v in expected.items()) and result["finish_reason"] == "stop"
    assert result["completion_tokens"] == len(expected_ids) and result["prompt_tokens"] == len(ids)
    port = free_port()
    server = subprocess.Popen([bins/"gem16-server", *profile, "--port", str(port)])
    path = "/v1/chat/completions"
    req = {"model": "inkling2-mini-k3", "messages": [{"role": "user", "content": prompt}],
           "max_tokens": limit, "temperature": 0, "reasoning_effort": "none"}
    try:
        deadline = time.monotonic() + 120
        while True:
            try:
                health = read_json(port, "/health")
                assert health["prefill_backend"] == ("tensor-k3" if args.tensor_prefill else "strict")
                assert health["decode_backend"] == ("direct-k3" if args.direct_k3_decode else "restored-k3")
                break
            except OSError:
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Inkling server startup failed")
                time.sleep(.2)
        assert health["kv_cache"] == "int8" and health["session_limit"] == 1 and health["sampling"]["enabled"]
        assert health["profile_id"] == read_json(port, "/v1/models")["data"][0]["id"] == req["model"]
        read_json(port, path, {**req, "tools": []}, 400)
        read_json(port, path, {**req, "max_tokens": 768}, 400)
        conn, response = request(port, path, {**req, "stream": True})
        try:
            first = next(line for line in response if line.startswith(b"data:"))
            handle = json.loads(first[5:])["id"]
            read_json(port, path, req, 429)
            assert read_json(port, path + "/" + handle + "/cancel", {})["cancelled"]
            rest = response.read()
            assert b"cancelled" in rest and b"[DONE]" in rest
        finally:
            conn.close()
        normal = read_json(port, path, req)
        answer = normal["choices"][0]
        assert answer["finish_reason"] == "stop"
        assert all(answer["message"].get(k, "") == v for k, v in expected.items())
        assert normal["usage"]["completion_tokens"] == len(expected_ids)
        conn, response = request(port, path, {**req, "stream": True, "stream_options": {"include_usage": True}})
        try:
            pieces = dict.fromkeys(expected, "")
            done = stop = False
            usage = None
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    done = True
                    break
                event = json.loads(line[6:])
                if event["usage"]:
                    usage = event["usage"]
                for choice in event["choices"]:
                    for k in pieces:
                        pieces[k] += choice["delta"].get(k, "")
                    stop |= choice["finish_reason"] == "stop"
            assert done and stop and pieces == expected and usage == normal["usage"]
        finally:
            conn.close()
        sampled = {**req, "temperature": .8, "top_p": .9, "seed": 914, "max_tokens": 16}
        left = read_json(port, path, sampled)
        right = read_json(port, path, sampled)
        assert left["choices"] == right["choices"] and left["usage"] == right["usage"]
        conn, resp = request(port, path, {**req, "stream": True, "messages": [{"role":"user","content":" some"*400}],
                                          "max_tokens": 100})
        next(line for line in resp if line.startswith(b"data:"))
        resp.close()
        conn.close()
        deadline = time.monotonic()+12
        while True:
            conn, resp = request(port, path, {**req, "max_tokens": 1})
            try:
                data = json.loads(resp.read())
                if resp.status == 200:
                    assert data["usage"]["completion_tokens"] == 1
                    break
                assert resp.status == 429 and time.monotonic()<deadline
            finally:
                conn.close()
            time.sleep(.1)
        print(json.dumps(dict(prompt_tokens=len(ids), output_tokens=len(expected_ids), eos=expected_ids[-1],
                              text=expected["content"], seeded_repeat=True, streaming=True,
                              cancel_and_reset=True, disconnect=True, occupied_slot=429), ensure_ascii=False))
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--bin-dir", type=Path, default=Path("build/Linux/blackwell-release/bin"))
    parser.add_argument("--runner", type=Path, default=Path("build/inkling-native/inkling-run"))
    parser.add_argument("--tensor-prefill", action="store_true")
    parser.add_argument("--direct-k3-decode", action="store_true")
    test(parser.parse_args())
