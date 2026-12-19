"""Stand-in for a new VM's API socket that is slow to start listening.

Usage: late_listener.py SOCK DELAY_S LOG

Binds SOCK at once, so the socket file exists, but calls listen() only after
DELAY_S seconds. Until then a connect is refused, as it is for a process that
the kernel stalls between bind() and listen(). After that it answers every
HTTP request with 204 and appends one line per request to LOG:
"<request line> <body>".
"""
import socket
import sys
import time


def main() -> int:
    sock_path, delay_s, log = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    time.sleep(delay_s)
    srv.listen(4)
    while True:
        conn, _ = srv.accept()
        data = b""
        while b"\r\n\r\n" not in data:
            chunk = conn.recv(65536)
            if not chunk:
                break
            data += chunk
        head, _, body = data.partition(b"\r\n\r\n")
        length = 0
        for line in head.split(b"\r\n")[1:]:
            name, _, value = line.partition(b":")
            if name.strip().lower() == b"content-length":
                length = int(value.strip())
        while len(body) < length:
            chunk = conn.recv(65536)
            if not chunk:
                break
            body += chunk
        with open(log, "ab") as f:
            f.write(head.split(b"\r\n")[0] + b" " + body + b"\n")
        conn.sendall(b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n")
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
