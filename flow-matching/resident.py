"""Windows GPU worker and SSH-side client for the local demo."""
import argparse
import contextlib
import gc
import json
from pathlib import Path
import re
import socket
import socketserver
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parent
ADDRESS = ("127.0.0.1", 48766)


class GPUWorker(socketserver.ThreadingTCPServer):
    def __init__(self):
        super().__init__(ADDRESS, Handler)
        self.job_lock = threading.Lock()
        self.prior = None
        self.state = "unloaded"

    def get_prior(self, model, prompt, guidance):
        if self.prior is None:
            self.state = "loading"
            print("Loading Wan on the GPU", flush=True)
            from wan import WanPrior
            self.prior = WanPrior(model, prompt, guidance)
        else:
            print("Reusing resident Wan", flush=True)
        self.state = "running"
        return self.prior


class Handler(socketserver.StreamRequestHandler):
    def reply(self, **message):
        self.wfile.write(json.dumps(message).encode() + b"\n")

    def handle(self):
        worker = self.server
        try:
            req = json.loads(self.rfile.readline(4096))
            action = req["action"]
            if action == "status":
                self.reply(state=worker.state)
            elif action == "unload":
                if not worker.job_lock.acquire(blocking=False):
                    self.reply(error="A reconstruction is active. Unload Wan after it finishes.")
                    return
                try:
                    if worker.prior is not None:
                        import torch
                        worker.prior = None
                        gc.collect()
                        torch.cuda.empty_cache()
                    worker.state = "unloaded"
                    self.reply(state=worker.state)
                finally:
                    worker.job_lock.release()
            elif action == "run":
                job = req["job"]
                if not re.fullmatch(r"[a-f0-9]{32}", job):
                    raise ValueError("Invalid job ID")
                folder = ROOT / "results" / "demo" / job
                self.reply(line="Waiting for GPU worker")
                with worker.job_lock:
                    try:
                        worker.state = "starting"
                        from main import main
                        args = ["--input", str(folder / "input.npz"), "--model", str(ROOT / "model"),
                                "--output", str(folder / "output"), "--steps", str(int(req["steps"])),
                                "--corrections", str(int(req["corrections"])), "--step-size", str(float(req["rate"]))]
                        with (folder / "resident.log").open("w", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                            main(args, worker.get_prior)
                    finally:
                        worker.state = "ready" if worker.prior is not None else "unloaded"
                self.reply(done=True)
            else:
                raise ValueError("Unknown action")
        except (Exception, SystemExit):
            self.reply(error=traceback.format_exc())


def connect(action):
    try:
        return socket.create_connection(ADDRESS, timeout=2)
    except (ConnectionRefusedError, TimeoutError):
        if action != "run":
            return None
    # WMI starts the resident process outside the lifetime of this SSH session.
    def ps_quote(value):
        return "'" + str(value).replace("'", "''") + "'"
    command = subprocess.list2cmdline([sys.executable, "-u", str(ROOT / "resident.py"), "serve"])
    script = ("$r = Invoke-CimMethod -ErrorAction Stop -ClassName Win32_Process -MethodName Create "
              "-Arguments @{CommandLine=" + ps_quote(command) + ";CurrentDirectory=" + ps_quote(ROOT) +
              "}; exit $r.ReturnValue")
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", script], check=True)
    for _ in range(100):
        try:
            return socket.create_connection(ADDRESS, timeout=2)
        except (ConnectionRefusedError, TimeoutError):
            time.sleep(.1)
    raise RuntimeError("GPU worker did not start")


def client(args):
    conn = connect(args.action)
    if conn is None:
        print(json.dumps({"state": "unloaded"}))
        return
    with conn:
        conn.settimeout(None)
        conn.sendall(json.dumps(vars(args)).encode() + b"\n")
        log = ROOT / "results" / "demo" / (args.job or "") / "resident.log"
        def follow():
            offset = 0
            while True:
                last_read = finished.is_set()
                if log.exists():
                    with log.open("rb") as source:
                        source.seek(offset)
                        sys.stdout.buffer.write(source.read())
                        sys.stdout.buffer.flush()
                        offset = source.tell()
                if last_read:
                    return
                finished.wait(.4)
        finished = threading.Event()
        watcher = None
        with conn.makefile("rb") as stream:
            try:
                for raw in stream:
                    msg = json.loads(raw)
                    if "error" in msg:
                        if args.action == "unload":
                            print(json.dumps(msg), flush=True)
                            return
                        raise RuntimeError(msg["error"])
                    if "line" in msg:
                        print(msg["line"], flush=True)
                        watcher = threading.Thread(target=follow, daemon=True)
                        watcher.start()
                    else:
                        print(json.dumps(msg), flush=True)
                        return
                raise RuntimeError("Lost connection to GPU worker")
            finally:
                finished.set()
                if watcher:
                    watcher.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["serve", "run", "status", "unload"])
    parser.add_argument("--job")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--corrections", type=int)
    parser.add_argument("--rate", type=float)
    options = parser.parse_args()
    if options.action == "serve":
        with GPUWorker() as server:
            server.serve_forever()
    else:
        client(options)
