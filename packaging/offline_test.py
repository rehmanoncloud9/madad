"""Proves the installed app works with every outside connection blocked.

In-process: any socket to a non-loopback address raises. Out of process: the
connections of the app and its children are sampled the whole time.

    python packaging/offline_test.py
"""
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT, outside = 8772, set()


def netstat(pids):
    out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        p = line.split()
        if len(p) >= 4 and p[-1] in pids and p[0] in ("TCP", "UDP"):
            far = p[2]
            if not far.startswith(("127.0.0.1", "[::1]", "0.0.0.0", "[::]", "*:*")):
                outside.add(far)


def main(data_dir):
    guard = os.path.join(ROOT, "packaging", "_guard")
    code = ("import socket\nreal=socket.socket.connect\n"
            "def only_local(self,a):\n"
            "    if isinstance(a,tuple) and a[0] not in('127.0.0.1','::1','localhost'):\n"
            "        raise OSError('blocked by offline test: %r'%(a,))\n"
            "    return real(self,a)\nsocket.socket.connect=only_local\n"
            f"import sys; sys.argv=['studio','--no-open','--port','{PORT}','--data-dir',{data_dir!r}]\n"
            "from brain.studio import main; main()")
    dead = {"HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9",
            "NO_PROXY": "127.0.0.1,localhost"}
    app = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, env={**os.environ, **dead},
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    threading.Thread(target=lambda: lines.extend(app.stdout), daemon=True).start()
    done = threading.Event()

    def watch():
        while not done.is_set():
            kids = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 f"(Get-CimInstance Win32_Process -Filter 'ParentProcessId={app.pid}').ProcessId"],
                capture_output=True, text=True).stdout.split()
            netstat({str(app.pid), *kids})
            time.sleep(1)
    threading.Thread(target=watch, daemon=True).start()
    url = f"http://127.0.0.1:{PORT}/api/"

    def call(path, body=None):
        req = urllib.request.Request(url + path, headers={
            "X-Madad": "1", "Content-Type": "application/json"},
            data=None if body is None else json.dumps(body).encode())
        t = time.time()
        raw = urllib.request.urlopen(req, timeout=240).read().decode()
        return raw, round(time.time() - t, 2)
    results = {}
    try:
        for _ in range(60):
            try:
                call("hello")
                break
            except OSError:
                time.sleep(1)
        for _ in range(90):
            if json.loads(call("state")[0])["ready"].get("slm"):
                break
            time.sleep(1)
        raw, t = call("search?q=what+is+normalization")
        results["search"] = {"ok": bool(json.loads(raw)["results"]), "s": t}
        raw, t = call("ask", {"q": "Why do we normalize a database?"})
        kinds = [json.loads(x)["type"] for x in raw.splitlines()]
        results["ask"] = {"ok": "claim" in kinds and "error" not in kinds, "s": t}
        raw, t = call("ask", {"q": "Who won the 2022 World Cup?"})
        results["refuse"] = {"ok": json.loads(raw.splitlines()[-1])["type"] == "refuse", "s": t}
        raw, t = call("quiz?n=6")
        results["quiz"] = {"ok": len(json.loads(raw)) > 0, "s": t}
        raw, t = call("plan?days=14&minutes=40&demo=1")
        results["plan"] = {"ok": json.loads(raw)["reviews"] > 0, "s": t}
        raw, t = call("organize/plan?sample=1", {})
        results["organize"] = {"ok": json.loads(raw)["summary"]["filed"] > 10, "s": t}
    finally:
        done.set()
        subprocess.run(["taskkill", "/PID", str(app.pid), "/T", "/F"], capture_output=True)
    blocked = [x for x in lines if "blocked by offline test" in x]
    report = {"results": results, "outside_connections_seen": sorted(outside),
              "attempts_blocked": len(blocked)}
    print(json.dumps(report, indent=1))
    with open(os.path.join(ROOT, "reports", "offline.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main(os.path.join(ROOT, "data"))
