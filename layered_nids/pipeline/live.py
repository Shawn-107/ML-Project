"""Live capture adapter: record your OWN traffic for a limited time into a local pcap, then analyse it with the same code
path as a replayed file ("capture, then analyse"; the detector can also score one packet at a time, so true streaming can be added
later without changing the layers).

Used only when the owner asks: the project's tests run on datasets (pcap and CSV files). On 2026-11-23 the owner asked for a live test and for a
capture button in the dashboard (dashboard/services.py runs this module in a separate process; rules layer only).

  python -m layered_nids.pipeline.live --seconds 60 --max-packets 200000          # needs Npcap; Windows asks for approval (UAC)

Safety rules built in:
  - hard limits: at most MAX_SECONDS and MAX_PACKETS per run, whatever you pass;
  - output only inside the project's data/live folder (nothing is uploaded; the file is yours to delete);
  - capture only starts when you run this command; it never runs in the background;
  - Npcap is installed admin-only: Windows shows an approval prompt; click Yes only for a capture you started.
Do not capture on shared or public networks: other people's traffic is not yours to record.

Limits: the packet detector needs tens of thousands of packets of clean traffic to learn before it can score (about 70,000 at its defaults),
so a short capture shows the capture path working but cannot produce packet alerts.

(This file holds: live, live_selftest.)
"""
from __future__ import annotations

import argparse
import http.client
import socket
import sys
import threading
import time
from pathlib import Path

from layered_nids.common import DATA
from layered_nids.packets import iter_packets
from layered_nids.pipeline.rules_layer import rules_evidence


# ==== from pipeline/live.py

LIVE_DIR = DATA / "live"
MAX_SECONDS = 3600
MAX_PACKETS = 2_000_000


def safe_output_path(path) -> Path:
    """The capture file must live inside data/live. Raises ValueError otherwise."""
    p = Path(path).resolve()
    root = LIVE_DIR.resolve()
    if root != p and root not in p.parents:
        raise ValueError(f"captures may only be written inside {root}")
    return p


def capture_to_pcap(path, seconds: float, max_packets: int, iface: str | None = None, sniffer=None, on_started=None) -> dict:
    """Capture up to `seconds` seconds or `max_packets` packets into a classic pcap at `path` (inside data/live).
    `sniffer(timeout, count, iface, on_packet, on_started)` is injectable for tests; the default is scapy's sniff (needs Npcap).
    `on_started()` is called once packets are actually being captured (after any approval prompt)."""
    if not (0 < seconds <= MAX_SECONDS):
        raise ValueError(f"seconds must be in (0, {MAX_SECONDS}]")
    if not (0 < max_packets <= MAX_PACKETS):
        raise ValueError(f"max_packets must be in (0, {MAX_PACKETS}]")
    out = safe_output_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    from scapy.utils import PcapWriter
    writer = PcapWriter(str(out), sync=False)
    seen = {"n": 0}

    def on_packet(pkt):
        writer.write(pkt)
        seen["n"] += 1

    if sniffer is None:
        def sniffer(timeout, count, iface, on_packet, on_started):
            from scapy.all import sniff
            sniff(timeout=timeout, count=count, iface=iface, store=False, prn=on_packet, started_callback=on_started)

    t0 = time.time()
    try:
        sniffer(seconds, max_packets, iface, on_packet, on_started or (lambda: None))
    finally:
        writer.close()
    return {"path": str(out), "packets": seen["n"], "seconds": round(time.time() - t0, 1), "bytes": out.stat().st_size}


def _send_test_request() -> None:
    """One harmless request that looks like a directory traversal (pipeline/live.py, selftest), sent shortly after the capture has started."""
    time.sleep(1.5)
    try:
        print(f"test request sent: HTTP {send_planted_request()['status']}", flush=True)
    except Exception as e:
        print(f"test request failed: {type(e).__name__}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Capture your own traffic for a limited time, then (optionally) analyse it.")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--max-packets", type=int, default=100_000)
    ap.add_argument("--iface", default=None, help="interface name (default: scapy's default)")
    ap.add_argument("--out", default=None, help="file name inside data/live (default: capture_<time>.pcap)")
    ap.add_argument("--test-request", action="store_true", help="send one harmless directory-traversal-looking request to example.com during the capture (shows that detection works)")
    ap.add_argument("--analyse", action="store_true", help="run the pipeline on the capture afterwards (needs enough packets)")
    a = ap.parse_args(argv)
    out = a.out or time.strftime("capture_%Y%m%d_%H%M%S.pcap")
    path = LIVE_DIR / Path(out).name
    print(f"capturing up to {a.seconds:g} s / {a.max_packets:,} packets into {path}", flush=True)
    print("Windows will ask for approval: click Yes only if you started this command.", flush=True)
    on_started = (lambda: threading.Thread(target=_send_test_request, daemon=True).start()) if a.test_request else None
    info = capture_to_pcap(path, a.seconds, a.max_packets, a.iface, on_started=on_started)
    print(f"captured {info['packets']:,} packets in {info['seconds']} s ({info['bytes'] / 1e6:.2f} MB)", flush=True)
    print(f"the file stays on this PC: delete it when you are done: {info['path']}", flush=True)
    if a.analyse:
        need = 55000 + 15000 + 2000
        if info["packets"] < need:
            print(f"not enough packets to analyse with the detector's defaults: need about {need:,}, got {info['packets']:,}. "
                  f"Capture longer, or analyse a replayed file instead.", flush=True)
        else:
            from layered_nids.pipeline.run import main as run_main
            run_main(["--pcap", info["path"], "--rules", "--name", Path(out).stem])


# ==== from pipeline/live.py, selftest
# Live self-test: does the capture -> detection chain work on REAL traffic?
#
# Run only when the owner asks (it was run once on 2026-11-23: 218 packets captured, parsed, and the planted request flagged by the rules layer).
#
#   python -m layered_nids.pipeline.live [--seconds 20] [--keep]
#
# What it does, in order:
#   1. captures your own traffic for a few seconds into data/live (Windows asks for approval: click Yes only if you started this);
#   2. while capturing, sends ONE harmless HTTP request to example.com (IANA's public test domain) whose path looks like a directory
#      traversal, with the made-up Host header trav.example. Our rules layer has a signature for exactly that pattern, so there is a known answer;
#   3. checks that the capture really contains that request (searches the saved bytes; nothing else is printed from the capture);
#   4. runs our rules layer on the saved file and looks for the traversal finding;
#   5. deletes the capture unless --keep is given.
# Only counts and the planted finding are printed. It proves the capture path, our packet parser and the rules layer work on real packets.
# It does NOT prove detection accuracy and it does not exercise the packet detector (which needs tens of thousands of clean packets to learn).

PLANTED_PATH = "/download?file=../../../../etc/passwd"           # a classic directory-traversal request
HOST = "example.com"                                             # where the request is sent (IANA's public test domain)
HOST_HEADER = "trav.example"                                     # the Host header of the planted request


def send_planted_request() -> dict:
    """One harmless GET to example.com. Returns the status and our local address (not printed beyond the summary)."""
    ip = socket.gethostbyname(HOST)
    conn = http.client.HTTPConnection(ip, 80, timeout=10)
    try:
        conn.request("GET", PLANTED_PATH, headers={"Host": HOST_HEADER, "User-Agent": "curl/8.0", "Accept": "*/*"})
        r = conn.getresponse()
        r.read(256)
        return {"status": r.status, "dst_ip": ip}
    finally:
        conn.close()


def selftest_main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--keep", action="store_true", help="keep the capture file (it contains your traffic)")
    a = ap.parse_args(argv)
    path = LIVE_DIR / time.strftime("selftest_%Y%m%d_%H%M%S.pcap")
    result: dict = {}
    started = threading.Event()
    t = threading.Thread(target=lambda: result.update(capture_to_pcap(path, a.seconds, 200_000, on_started=started.set)), daemon=True)
    print("capturing... (click Yes on the Windows approval prompt)", flush=True)
    t.start()
    if not started.wait(timeout=90):                             # wait until packets are really being captured (approval prompt included)
        print("the capture did not start within 90 s (approval refused?)", flush=True)
    time.sleep(1.5)
    try:
        sent = send_planted_request()
        print(f"planted request sent: HTTP {sent['status']} from {HOST}", flush=True)
    except Exception as e:
        sent = None
        print(f"planted request FAILED: {type(e).__name__}: {e}", flush=True)
    t.join(timeout=a.seconds + 60)
    if not result:
        print("RESULT: no capture was made (approval refused or capture failed).")
        return 1
    print(f"captured {result['packets']:,} packets in {result['seconds']} s ({result['bytes'] / 1e6:.2f} MB)", flush=True)

    ok_parse = ok_req = False
    n_parsed = 0
    try:
        n_parsed = sum(1 for _ in iter_packets(path))
        ok_parse = n_parsed == result["packets"]
        ok_req = PLANTED_PATH.encode() in Path(path).read_bytes()
        print(f"our parser reads {n_parsed:,} packets back (match: {ok_parse}); planted request present in the capture: {ok_req}", flush=True)
        if result["packets"] < 20:
            print("(very few packets: check that the right network interface was used)", flush=True)
        ev = rules_evidence(iter_packets(path))
        trav = [e for e in ev if "traversal" in (e.reason + str(e.detail.get("trail", ""))).lower()]
        print(f"rules layer on the saved capture: {len(ev)} evidence items total; {len(trav)} directory-traversal finding(s)", flush=True)
        for e in trav[:2]:
            print(f'   finding: "{e.reason}" - internal host attributed: {e.host}', flush=True)
        others = sorted({e.reason[:60] for e in ev if e not in trav})
        if others:
            print(f"   other findings on your real traffic: {others[:5]}", flush=True)
        verdict = bool(sent) and ok_parse and ok_req and len(trav) >= 1
    finally:
        if not a.keep:
            Path(path).unlink(missing_ok=True)
            print("capture file deleted", flush=True)
        else:
            print(f"capture kept (contains your traffic): {path}", flush=True)
    print("RESULT:", "PASS: real capture -> parser -> rules layer flagged the planted request" if verdict else
          "FAIL or INCOMPLETE: see the lines above", flush=True)
    return 0 if verdict else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":      # python -m layered_nids.pipeline.live selftest [--seconds 20] [--keep]
        sys.argv.pop(1)
        raise SystemExit(selftest_main())
    main()
