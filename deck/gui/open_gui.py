"""Open the DoA Verification Bench GUI in the browser.

    python deck/gui/open_gui.py [--port 8790]

Rebuilds the page (build_gui.py) when doa_verify.html or its data is newer than the built page,
starts the seed runner (seed_server.py) unless one already answers on the port, waits until it
serves, then opens the browser. A runner this script started keeps running here: Ctrl+C stops it.
"""
import argparse, json, socket, subprocess, sys, time, urllib.request, webbrowser
from pathlib import Path

import build_gui

HERE = Path(__file__).resolve().parent
PORT = 8790                 # seed_server.py's default port
PING_TIMEOUT_S = 5.0        # the runner answers one request at a time; a seed rerun takes ~1-2 s
POLL_S = 1.0                # wait between pings while the runner loads its models
MAX_PORT_TRIES = 10         # ports past --port to try when another program holds it


def ping(port):
    """True when a seed runner answers on the port. Other local GUIs answer /api/ping with "ok"
    too, so the runner is told apart by the realization count its ping reports."""
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/api/ping", timeout=PING_TIMEOUT_S) as r:
            j = json.load(r)
            return j.get("ok") is True and "realizations" in j
    except (OSError, ValueError):
        return False


def port_in_use(port):
    """True when anything accepts connections on the port."""
    with socket.socket() as s:
        return s.connect_ex(("localhost", port)) == 0


def find_port(port):
    """The first port from `port` on that a seed runner answers or nothing holds: another program
    (e.g. a different GUI's http.server) on the default port would otherwise be opened instead."""
    for p in range(port, port + MAX_PORT_TRIES + 1):
        if ping(p) or not port_in_use(p):
            return p
        print(f"port {p} is held by another program; trying {p + 1}")
    sys.exit(f"ports {port}-{port + MAX_PORT_TRIES} are all held by other programs: pass --port")


def build_if_stale():
    if not build_gui.DATA.exists():
        sys.exit(f"no GUI data at {build_gui.DATA}: run python deck/export_gui_data.py first")
    newest = max(build_gui.SRC.stat().st_mtime, build_gui.DATA.stat().st_mtime)
    if not build_gui.OUT.exists() or build_gui.OUT.stat().st_mtime < newest:
        print("rebuilding the GUI page (its source or data changed) ...", flush=True)
        build_gui.main()


def main():
    ap = argparse.ArgumentParser(description="Open the DoA Verification Bench GUI.")
    ap.add_argument("--port", type=int, default=PORT)
    port = find_port(ap.parse_args().port)
    url = f"http://localhost:{port}/"
    build_if_stale()
    if ping(port):
        print(f"seed runner already serving at {url}")
        webbrowser.open(url)
        return
    srv = subprocess.Popen([sys.executable, "-u", str(HERE / "seed_server.py"), "--port", str(port)])
    print(f"starting the seed runner for {url}; it loads every model before it serves (~15-30 s) ...", flush=True)
    while not ping(port):
        if srv.poll() is not None:
            sys.exit(f"seed runner exited (code {srv.returncode}) before serving")
        time.sleep(POLL_S)
    webbrowser.open(url)
    print(f"GUI at {url}  -- Ctrl+C stops the seed runner", flush=True)
    try:
        srv.wait()
    except KeyboardInterrupt:
        srv.terminate()
        srv.wait()


if __name__ == "__main__":
    main()
