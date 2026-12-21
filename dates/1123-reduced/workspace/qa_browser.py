#!/usr/bin/env python3
"""Check the offline PCA page in local Firefox via its Marionette interface."""

from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


class FirefoxSession:
    def __init__(self, connection: socket.socket):
        self.connection = connection
        self.stream = connection.makefile("rb")
        self.message_id = 0
        self.read()

    def read(self):
        length = bytearray()
        while True:
            value = self.stream.read(1)
            if value == b":":
                break
            if not value:
                raise RuntimeError("Firefox Marionette connection closed")
            length.extend(value)
        return json.loads(self.stream.read(int(length)))

    def command(self, name, arguments):
        self.message_id += 1
        body = json.dumps([0, self.message_id, name, arguments]).encode()
        self.connection.sendall(str(len(body)).encode() + b":" + body)
        response = self.read()
        if response[2] is not None:
            raise RuntimeError(response[2])
        return response[3]

    def javascript(self, script):
        result = self.command("WebDriver:ExecuteScript", {
            "script": script, "args": [], "newSandbox": True,
            "sandbox": None, "line": 1, "filename": "pca-qa",
        })
        return result.get("value", result) if isinstance(result, dict) else result


def main():
    qa = HERE / "qa"
    qa.mkdir(exist_ok=True)
    with socket.socket() as temporary_socket:
        temporary_socket.bind(("127.0.0.1", 0))
        port = temporary_socket.getsockname()[1]
    with TemporaryDirectory(prefix="firefox-", dir=qa) as profile:
        preferences = {
            "marionette.port": port, "marionette.enabled": True,
            "webgl.force-enabled": True, "webgl.disabled": False,
            "gfx.webrender.software": True, "gfx.webrender.all": True,
            "webgl.out-of-process": False,
        }
        Path(profile, "user.js").write_text("\n".join(
            f"user_pref({json.dumps(key)}, {json.dumps(value)});"
            for key, value in preferences.items()
        ))
        environment = dict(os.environ, LIBGL_ALWAYS_SOFTWARE="1", MOZ_WEBRENDER="1")
        with (qa / "firefox.log").open("w") as log:
            process = subprocess.Popen([
                "/usr/bin/firefox", "--headless", "--no-remote", "--profile", profile,
                "--marionette",
            ], stdout=log, stderr=subprocess.STDOUT, env=environment)
            try:
                for _ in range(150):
                    try:
                        connection = socket.create_connection(("127.0.0.1", port), timeout=1)
                        break
                    except OSError:
                        if process.poll() is not None:
                            raise RuntimeError("Firefox exited; inspect qa/firefox.log")
                        time.sleep(0.2)
                else:
                    raise RuntimeError("Firefox did not start Marionette")
                connection.settimeout(30)
                session = FirefoxSession(connection)
                session.command("WebDriver:NewSession", {"capabilities": {"alwaysMatch": {}}})
                session.command("WebDriver:SetWindowRect", {"width": 1600, "height": 1100})
                session.command("WebDriver:Navigate", {
                    "url": (HERE / "pca/pca_validation_standalone.html").as_uri()
                })
                state = session.javascript("return {ready: document.documentElement.dataset.ready, error: document.documentElement.dataset.error, text: document.querySelector('#description').textContent};")
                if state.get("ready") != "true":
                    raise RuntimeError(f"PCA page did not initialize: {state}")
                captures = []
                for alias in ("iv", "ev"):
                    session.javascript(f"document.querySelector('#split-select').value = '{alias}'; document.querySelector('#split-select').dispatchEvent(new Event('change'));")
                    for mode in ("health", "sex", "indicator"):
                        session.javascript(f"const radio = document.querySelector('input[name=\"color-by\"][value=\"{mode}\"]'); radio.checked = true; radio.dispatchEvent(new Event('change'));")
                        if mode == "indicator":
                            session.javascript("document.querySelector('#indicator-select').value = '8'; document.querySelector('#indicator-select').dispatchEvent(new Event('change'));")
                        info = session.javascript("return {split: document.documentElement.dataset.split, description: document.querySelector('#description').textContent, counts: [...document.querySelectorAll('.count')].map(x=>x.textContent), canvases: [...document.querySelectorAll('.webgl-canvas')].map(x=>({width:x.width, height:x.height, renderer:x.dataset.renderer, lost:x.dataset.renderer==='webgl'?x.getContext('webgl').isContextLost():false, error:x.dataset.renderer==='webgl'?x.getContext('webgl').getError():0}))};")
                        if info["split"] != alias or len(info["canvases"]) != 2:
                            raise RuntimeError(f"split switching failed: {info}")
                        if any(canvas["lost"] or canvas["error"] for canvas in info["canvases"]):
                            raise RuntimeError(f"WebGL context error: {info}")
                        screenshot = session.command("WebDriver:TakeScreenshot", {"full": False})
                        value = screenshot.get("value", screenshot) if isinstance(screenshot, dict) else screenshot
                        image = qa / f"pca_{alias}_{mode}.png"
                        image.write_bytes(base64.b64decode(value))
                        captures.append({"mode": mode, "image": image.name, **info})
                before_rotation = session.command("WebDriver:TakeScreenshot", {"full": False})
                session.command("WebDriver:PerformActions", {"actions": [{
                    "type": "pointer", "id": "mouse", "parameters": {"pointerType": "mouse"},
                    "actions": [
                        {"type": "pointerMove", "duration": 0, "origin": "viewport", "x": 400, "y": 650},
                        {"type": "pointerDown", "button": 0},
                        {"type": "pointerMove", "duration": 300, "origin": "pointer", "x": 100, "y": -60},
                        {"type": "pointerUp", "button": 0},
                    ],
                }]})
                after_rotation = session.command("WebDriver:TakeScreenshot", {"full": False})
                if before_rotation == after_rotation:
                    raise RuntimeError("Mouse dragging did not change the PCA image")
                value = after_rotation.get("value", after_rotation) if isinstance(after_rotation, dict) else after_rotation
                (qa / "pca_ev_rotated.png").write_bytes(base64.b64decode(value))
                captures.append({"mouse_drag_rotation": "PASS", "image": "pca_ev_rotated.png"})
                (qa / "browser_checks.json").write_text(json.dumps(captures, ensure_ascii=False, indent=2))
                print(f"Firefox offline page, both splits and all color modes: PASS ({len(captures)} screenshots)")
                session.command("WebDriver:DeleteSession", {})
                connection.close()
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    main()
