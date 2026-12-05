"""
Build a CA bundle that Python's HTTPS stack will actually accept on a
network that inspects TLS.

WHY THIS EXISTS

Corporate proxies and some antivirus products terminate HTTPS and re-sign
it with a local root certificate. Windows trusts that root, so browsers
work. Python's `requests` (and therefore huggingface_hub, which downloads
the CLIP and embedding models) instead trusts only certifi's fixed bundle,
which has never heard of it. The result is:

    SSLError: certificate verify failed: unable to get local issuer certificate

This script writes certifi's bundle plus every root in the Windows
certificate store to config/ca_bundle.pem. config/config.py picks that
file up automatically on import and points REQUESTS_CA_BUNDLE,
SSL_CERT_FILE and CURL_CA_BUNDLE at it.

Run:
    python -m scripts.make_ca_bundle

Re-run it if your organisation rotates its root certificate. The generated
file is machine-specific and git-ignored - it should not be committed.

On macOS/Linux, or any network without TLS inspection, you never need this.
"""

import os
import ssl
import sys

OUTPUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "ca_bundle.pem")


def collect_system_roots() -> list[str]:
    """Every trusted root/intermediate Windows knows about, as PEM text."""
    if not hasattr(ssl, "enum_certificates"):
        return []

    pems, seen = [], set()
    for store in ("ROOT", "CA"):
        try:
            certificates = ssl.enum_certificates(store)
        except Exception as exc:  # noqa: BLE001
            print(f"  could not read the '{store}' store: {exc}")
            continue
        for cert_bytes, encoding, _trust in certificates:
            if encoding != "x509_asn" or cert_bytes in seen:
                continue
            seen.add(cert_bytes)
            try:
                pems.append(ssl.DER_cert_to_PEM_cert(cert_bytes))
            except Exception:  # noqa: BLE001, S112
                continue
    return pems


def main() -> int:
    try:
        import certifi
    except ImportError:
        print("certifi is not installed - run: pip install certifi")
        return 1

    if not hasattr(ssl, "enum_certificates"):
        print(
            "This script only does something on Windows. On macOS/Linux the "
            "system trust store is already used, so no bundle is needed."
        )
        return 0

    roots = collect_system_roots()
    if not roots:
        print("No system certificates found - nothing to add to certifi's bundle.")
        return 1

    with open(certifi.where(), "r", encoding="utf-8") as f:
        base = f.read()

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as f:
        f.write(base.rstrip())
        f.write("\n\n# ---- certificates from the Windows trust store ----\n\n")
        f.write("\n".join(roots))

    print(f"Wrote {OUTPUT}")
    print(f"  certifi roots + {len(roots)} system certificates")
    print("Restart the app (and any terminal) to pick it up.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
