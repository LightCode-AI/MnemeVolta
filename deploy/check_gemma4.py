"""Local readiness and optional end-to-end checks. Never print credentials or replies."""

import argparse
import http.client
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


class Check:
    def __init__(self, port):
        self.port = port
        self.key = os.environ.pop("QV_API_KEY", None)

    def fetch(self, path, body=None, status=200, auth=True):
        headers = {"Content-Type": "application/json"}
        if self.key is not None and auth:
            headers["Authorization"] = "Bearer " + self.key
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=90 if body else 4)
        try:
            c.request("POST" if body else "GET", path, json.dumps(body) if body else None, headers)
            response = c.getresponse()
            if response.status != status:
                raise RuntimeError(f"unexpected HTTP {response.status} at {path}")
            if status != 200:
                response.read()
                return
            if body and body.get("stream"):
                events = [line[6:].strip() for line in response if line.startswith(b"data: ")]
                require(events and events[-1] == b"[DONE]", "unterminated SSE")
                return [json.loads(e) for e in events[:-1]]
            return json.load(response)
        finally:
            c.close()

    def ready(self, seconds):
        until = time.monotonic() + seconds
        while True:
            try:
                return self.fetch("/health")
            except (OSError, http.client.HTTPException, RuntimeError):
                if time.monotonic() >= until:
                    raise RuntimeError("Gemma service did not become ready") from None
                time.sleep(1)

    def verify(self, args):
        data = self.ready(args.wait)
        require(data.get("backend") == "mneme-gemma4" and data.get("tp") == 2, "wrong backend")
        for key, value in [
            ("slots", args.slots),
            ("context_per_slot", args.context),
            ("rope", args.rope),
            ("proposals", args.proposals),
            ("vision", True if args.vision else None),
        ]:
            if value is not None:
                require(data.get(key) == value, "unexpected " + key)
        if self.key is not None:
            self.fetch("/v1/models", status=401, auth=False)
        model = data["model"]
        require(self.fetch("/v1/models")["data"][0]["id"] == model, "wrong advertised model")
        path = "/v1/chat/completions"
        if args.probe:

            def request(job):
                name, question, expected = job
                body = dict(
                    model=name,
                    messages=[dict(role="user", content=question)],
                    stream=True,
                    stream_options={"include_usage": True},
                    temperature=0,
                    store=False,
                    max_completion_tokens=48,
                    reasoning_effort="off",
                )
                events = self.fetch(path, body)
                require(events and all(e.get("model") == model for e in events), "wrong response model")
                require(events[-1]["usage"]["completion_tokens"] > 0, "missing usage")
                answers = [c for e in events for c in e["choices"]]
                require(answers and answers[-1]["finish_reason"] == "stop", "unexpected finish")
                text = "".join(c["delta"].get("content", "") for c in answers)
                require(text.strip() == expected, "arithmetic probe failed")

            jobs = [
                (model, "Reply with just the number for 17 + 25.", "42"),
                (args.alias or model, "只回答数字。七乘以九等于几？", "63"),
            ]
            with ThreadPoolExecutor(min(2, data["slots"])) as pool:
                list(pool.map(request, jobs))
            self.fetch(
                path,
                dict(
                    model=model, messages=[dict(role="user", content="test")], max_completion_tokens=64001
                ),
                status=400,
            )
            self.fetch(
                path,
                dict(model=model + "-missing", messages=[dict(role="user", content="test")]),
                status=404,
            )
            if args.vision:
                import base64
                from io import BytesIO

                from PIL import Image

                image = BytesIO()
                Image.new("RGB", (128, 128), "red").save(image, "PNG")
                url = "data:image/png;base64," + base64.b64encode(image.getvalue()).decode()
                parts = [
                    dict(type="image_url", image_url=dict(url=url)),
                    dict(type="text", text="Which color is the image? Answer in one English word."),
                ]
                result = self.fetch(
                    path,
                    dict(
                        model=model,
                        messages=[dict(role="user", content=parts)],
                        temperature=0,
                        max_tokens=32,
                    ),
                )
                answer = result["choices"][0]["message"]["content"]
                require("red" in answer.lower(), "image probe failed")
        print(
            json.dumps(
                dict(
                    ready=True,
                    backend=data["backend"],
                    model=model,
                    slots=data["slots"],
                    context=data["context_per_slot"],
                    rope=data["rope"],
                    proposals=data["proposals"],
                    vision=data["vision"],
                    authenticated=bool(self.key),
                    probe=args.probe,
                )
            )
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wait", type=int, default=0, help="startup deadline in seconds")
    p.add_argument("--port", type=int, default=int(os.getenv("QV_PORT", "8094")))
    p.add_argument("--context", type=int)
    p.add_argument("--slots", type=int)
    p.add_argument("--rope", choices=("native", "yarn", "retuned"))
    p.add_argument("--proposals", type=int, choices=(0, 1, 3))
    p.add_argument("--vision", action="store_true")
    p.add_argument("--alias", help="send the second probe using this legacy model ID")
    p.add_argument("--probe", action="store_true", help="also send real inference requests on loopback")
    args = p.parse_args()
    if args.alias and not args.probe:
        p.error("--alias needs --probe")
    Check(args.port).verify(args)


if __name__ == "__main__":
    main()
