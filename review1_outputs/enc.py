#!/usr/bin/env python3
"""enc.py - Encrypt one or more images into a single JSON container.

Usage:
    python enc.py -o encrypted.json [-p PASSWORD] [img1 img2 ...]

Defaults: encrypts the two project figures with password "modal-net".
Uses stdlib-only authenticated encryption (PBKDF2-HMAC-SHA256 key
derivation, SHA-256 counter-mode keystream XOR, HMAC-SHA256 per file).
"""

import argparse
import base64
import hashlib
import hmac
import json
import os
import sys

DEFAULT_IMAGES = [
    os.path.join("results", "figures", "figS_confusion_recal.png"),
    os.path.join("results", "phase3b_joint", "p3b_joint", "xai",
                 "boundary_ddr_test__messidor_test", "fig_xai_boundary.png"),
]
DEFAULT_PASSWORD = "modal-net"
KDF_ITERS = 200_000
VERSION = 1


def keystream(key: bytes, nonce: bytes, length: int) -> bytes:
    """SHA-256 counter-mode keystream of the requested length."""
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hashlib.sha256(
            key + nonce + counter.to_bytes(8, "big")).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


def xor_bytes(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b))


def encrypt_file(path: str, key: bytes) -> dict:
    with open(path, "rb") as f:
        data = f.read()
    nonce = os.urandom(16)
    ct = xor_bytes(data, keystream(key, nonce, len(data)))
    mac = hmac.new(key, nonce + ct, hashlib.sha256).digest()
    return {
        "relpath": path.replace(os.sep, "/"),
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "hmac": base64.b64encode(mac).decode("ascii"),
        "ciphertext": base64.b64encode(ct).decode("ascii"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images", nargs="*", default=None,
                    help="Image files to encrypt (default: the 2 project figures)")
    ap.add_argument("-o", "--output", default="encrypted.json",
                    help="Output JSON container (default: encrypted.json)")
    ap.add_argument("-p", "--password", default=DEFAULT_PASSWORD,
                    help=f"Encryption password (default: {DEFAULT_PASSWORD})")
    args = ap.parse_args()

    images = args.images if args.images else DEFAULT_IMAGES
    missing = [p for p in images if not os.path.isfile(p)]
    if missing:
        print("ERROR: input file(s) not found:", *missing, sep="\n  ")
        return 1

    salt = os.urandom(16)
    key = hashlib.pbkdf2_hmac("sha256", args.password.encode("utf-8"),
                              salt, KDF_ITERS)

    files = []
    for img in images:
        entry = encrypt_file(img, key)
        files.append(entry)
        print(f"encrypted: {entry['relpath']} ({entry['size']} bytes)")

    container = {
        "format": "modal-net-imgjson",
        "version": VERSION,
        "kdf": {"algo": "pbkdf2_hmac_sha256",
                "iters": KDF_ITERS,
                "salt": base64.b64encode(salt).decode("ascii")},
        "files": files,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(container, f, indent=2)
    print(f"wrote {args.output} ({os.path.getsize(args.output)} bytes, "
          f"{len(files)} image(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
