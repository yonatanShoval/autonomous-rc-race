"""Find the car by itself, and write a report when that fails."""
import platform
import socket
import subprocess
import time
from pathlib import Path

import cv2

DEFAULT_IP = "172.16.11.1"                 # course starter code
RTSP_PATHS = ("/live/ch00_1", "/live/ch00_0", "/live/ch0", "/live", "/stream1", "/11", "/")
REPORT = Path(__file__).with_name("report.txt")


def my_addresses():
    found = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.append(info[4][0])
    except OSError:
        pass
    for target in (DEFAULT_IP, "192.168.1.1", "8.8.8.8"):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect((target, 80))
            found.append(s.getsockname()[0])
        except OSError:
            pass
        finally:
            s.close()
    return sorted({a for a in found if not a.startswith("127.")})


def candidates():
    """The starter address first, then the .1 device of every network we are on."""
    ips = [DEFAULT_IP] + [a.rsplit(".", 1)[0] + ".1" for a in my_addresses()]
    return list(dict.fromkeys(ips + ["192.168.1.1", "192.168.4.1", "192.168.100.1"]))


def rtsp_reply(ip, path, port=554, timeout=1.5):
    """First line of the answer to an RTSP DESCRIBE, or "" if nobody answers."""
    try:
        with socket.create_connection((ip, port), timeout=timeout) as s:
            s.sendall(f"DESCRIBE rtsp://{ip}:{port}{path} RTSP/1.0\r\nCSeq: 1\r\n"
                      "Accept: application/sdp\r\n\r\n".encode())
            return s.recv(200).decode(errors="replace").split("\r\n")[0]
    except OSError:
        return ""


def port_open(ip, port=554, timeout=0.8):
    try:
        socket.create_connection((ip, port), timeout=timeout).close()
        return True
    except OSError:
        return False


def find_car(ips=None, port=554):
    """(ip, video url) or None."""
    for ip in ips or candidates():
        if not port_open(ip, port):
            continue
        for path in RTSP_PATHS:
            if " 200" in rtsp_reply(ip, path, port):
                return ip, f"rtsp://{ip}:{port}{path}" if port != 554 else f"rtsp://{ip}{path}"
        # it speaks on the video port but we could not confirm a path: try the usual one
        return ip, f"rtsp://{ip}{RTSP_PATHS[0]}"
    return None


def _run(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=8).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return f"({exc})"


def write_report(notes):
    lines = [f"time: {time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"system: {platform.system()} {platform.release()}",
             f"python: {platform.python_version()}  opencv: {cv2.__version__}",
             f"my addresses: {my_addresses()}"]
    if platform.system() == "Windows":
        wifi = [l.strip() for l in _run("netsh", "wlan", "show", "interfaces").splitlines()
                if l.strip().startswith(("SSID", "State", "Signal"))]
        lines.append(f"wifi: {wifi}")
    for ip in candidates():
        is_open = port_open(ip)
        lines.append(f"{ip}: video port {'OPEN' if is_open else 'closed'}")
        if is_open:
            lines += [f"    {p} -> {rtsp_reply(ip, p)!r}" for p in RTSP_PATHS]
    lines += ["", "what happened:"] + list(notes)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
