#!/usr/bin/env python3
"""dec.py - Decrypt images from a single JSON container made by enc.py.

Usage:
    python dec.py [encrypted.json] [-o OUTPUT_DIR] [-p PASSWORD]

Container argument is optional: with no argument it auto-picks
"encrypted.json" (then "test_encrypted.json") from the current folder.

Restores every image to OUTPUT_DIR/<original relative path>, recreating
the folder structure. Default OUTPUT_DIR is "restored" so originals are
never overwritten. Verifies HMAC and SHA-256 before writing anything.
"""

import argparse
import base64
import hashlib
import hmac
import json
import os
import sys

DEFAULT_PASSWORD = "modal-net"
DEFAULT_CONTAINERS = ["encrypted.json", "test_encrypted.json"]


def find_container() -> str:
    """Pick a container JSON when none was given on the command line."""
    for name in DEFAULT_CONTAINERS:
        if os.path.isfile(name):
            return name
    candidates = sorted(f for f in os.listdir(".") if f.endswith(".json"))
    if candidates:
        print("ERROR: no default container found. Available JSON files:")
        for c in candidates:
            print(f"  {c}")
        print("Run: python dec.py <that_file.json>")
    else:
        print("ERROR: no container found (no *.json in current folder).")
    sys.exit(1)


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


def decrypt_entry(entry: dict, key: bytes) -> bytes:
    nonce = base64.b64decode(entry["nonce"])
    ct = base64.b64decode(entry["ciphertext"])
    expected_mac = base64.b64decode(entry["hmac"])
    actual_mac = hmac.new(key, nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(expected_mac, actual_mac):
        raise ValueError(
            f"HMAC verification failed for {entry['relpath']} "
            "(wrong password or corrupted container)")
    data = xor_bytes(ct, keystream(key, nonce, len(ct)))
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {entry['relpath']}")
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("container", nargs="?", default=None,
                    help="JSON container produced by enc.py "
                         "(default: encrypted.json, then test_encrypted.json)")
    ap.add_argument("-o", "--outdir", default="restored",
                    help="Output root directory (default: restored)")
    ap.add_argument("-p", "--password", default=DEFAULT_PASSWORD,
                    help=f"Decryption password (default: {DEFAULT_PASSWORD})")
    args = ap.parse_args()

    container_path = args.container if args.container else find_container()
    print(f"container: {container_path}")

    try:
        with open(container_path, "r", encoding="utf-8") as f:
            container = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"ERROR: cannot read container: {e}")
        return 1

    if container.get("format") != "modal-net-imgjson":
        print("ERROR: not a modal-net-imgjson container")
        return 1

    kdf = container["kdf"]
    salt = base64.b64decode(kdf["salt"])
    key = hashlib.pbkdf2_hmac("sha256", args.password.encode("utf-8"),
                              salt, kdf["iters"])

    # Decrypt everything first (verify-before-write): nothing is written
    # if any entry fails authentication.
    blobs = []
    try:
        for entry in container["files"]:
            blobs.append((entry["relpath"], decrypt_entry(entry, key)))
            print(f"verified: {entry['relpath']}")
    except ValueError as e:
        print(f"ERROR: {e}")
        return 1

    for relpath, data in blobs:
        dest = os.path.join(args.outdir, *relpath.split("/"))
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        with open(dest, "wb") as f:
            f.write(data)
        print(f"restored: {dest} ({len(data)} bytes)")

    print(f"done: {len(blobs)} image(s) restored under {args.outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
