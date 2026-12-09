"""Keep a stable llama-swap port while a frozen Radeon PDX worker uses port 0."""

import json
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time


def serve(router_port, command):
    # Select the same GPU used by the qualified Radeon entries.
    vram = Path("/sys/bus/pci/devices/0000:0a:00.0/mem_info_vram_used")
    initial_vram = int(vram.read_text())
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log = None
    proxy = None
    with subprocess.Popen([*command, "--port", "0"], stderr=subprocess.PIPE) as worker:
        try:
            # The daemon announces the bound port before allocating its arena.
            line = worker.stderr.readline()
            sys.stderr.buffer.write(line)
            sys.stderr.buffer.flush()
            listener = json.loads(line)
            if listener["listen"] != "127.0.0.1" or not 0 < listener["port"] < 65536:
                raise ValueError("invalid PDX loopback listener")

            def copy_log():
                for line in worker.stderr:
                    sys.stderr.buffer.write(line)
                    sys.stderr.buffer.flush()

            log = threading.Thread(target=copy_log)
            log.start()
            if not stopping:
                proxy = subprocess.Popen([
                    "/usr/bin/systemd-socket-activate", "--now",
                    "--listen=127.0.0.1:" + str(router_port),
                    "/usr/lib/systemd/systemd-socket-proxyd",
                    "127.0.0.1:" + str(listener["port"]),
                ])
            while not stopping and worker.poll() is None and proxy.poll() is None:
                time.sleep(0.005)
            return 0 if stopping else (worker.returncode or proxy.returncode or 1)
        finally:
            for child in (proxy, worker):
                if child is not None and child.poll() is None:
                    child.terminate()
            for child in (proxy, worker):
                if child is not None:
                    child.wait()
            if log is not None:
                log.join()
            # The DRM client exits before the board counter sees the arena free.
            # Allow for desktop activity while waiting for the next worker's admission.
            deadline = time.monotonic() + 2
            while int(vram.read_text()) > initial_vram + (256 << 20):
                if time.monotonic() >= deadline:
                    print("Radeon headroom changed during PDX service", file=sys.stderr)
                    break
                time.sleep(0.005)


if __name__ == "__main__":
    port = int(sys.argv[1])
    if not 0 < port < 65536 or len(sys.argv) < 3:
        sys.exit("usage: llama_swap_pdx.py ROUTER_PORT PARADOX_RUN [ARGS...]")
    sys.exit(serve(port, sys.argv[2:]))
