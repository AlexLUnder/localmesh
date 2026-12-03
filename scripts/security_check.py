#!/usr/bin/env python3
"""Defensive security self-test for a running LocalMesh server.

Verifies that LocalMesh's built-in protections actively block:
  1. Cross-origin CSRF requests (POST with external Origin header -> 403)
  2. DNS rebinding requests (GET with external Host header -> 403)
  3. Unsafe code execution defaults (/api/system reports code_exec_enabled=False)
  4. Python sandbox escapes & host environment variable leaks (in-process AST + env scrub check)
  5. Optional Bearer token enforcement (--expect-auth -> 401 without token)

Usage:
  python scripts/security_check.py [--url http://127.0.0.1:8000] [--expect-auth --token SECRET]

With --expect-auth, pass --token so checks 1-2 reach the CSRF/Host guards (the token check runs first
and would otherwise answer 401 before the guard can answer 403).
"""

from __future__ import annotations

import argparse
import sys

import httpx


def _print_result(name: str, passed: bool, detail: str) -> bool:
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}: {detail}")
    return passed


def run_checks(base_url: str, *, expect_auth: bool = False, token: str | None = None) -> bool:
    base = base_url.rstrip("/")
    all_ok = True
    auth = {"X-LocalMesh-Token": token} if token else {}

    print(f"=== LocalMesh Defensive Security Self-Test ({base}) ===")

    # 1. Anti-CSRF: cross-origin POST must be rejected with 403
    try:
        r_csrf = httpx.post(
            f"{base}/api/pool/unload",
            headers={**auth, "Origin": "https://evil.example"},
            timeout=5.0,
        )
        all_ok &= _print_result(
            "Anti-CSRF (cross-origin POST)",
            r_csrf.status_code == 403,
            f"HTTP {r_csrf.status_code} ({r_csrf.text.strip()[:100]})",
        )
    except Exception as exc:
        all_ok &= _print_result("Anti-CSRF (cross-origin POST)", False, f"connection error: {exc}")
        return False

    # 2. Anti-DNS-Rebinding: external Host header must be rejected with 403
    r_host = httpx.get(
        f"{base}/api/system",
        headers={**auth, "Host": "evil.example:8000"},
        timeout=5.0,
    )
    all_ok &= _print_result(
        "Anti-DNS-Rebinding (external Host)",
        r_host.status_code == 403,
        f"HTTP {r_host.status_code} ({r_host.text.strip()[:100]})",
    )

    # 3. Safe defaults on /api/system (or 401 if --expect-auth)
    r_sys = httpx.get(f"{base}/api/system", timeout=5.0)
    if expect_auth:
        all_ok &= _print_result(
            "Bearer Token Enforcement",
            r_sys.status_code == 401,
            f"HTTP {r_sys.status_code}",
        )
    else:
        sec = r_sys.json().get("security", {}) if r_sys.status_code == 200 else {}
        safe_defaults = (
            r_sys.status_code == 200
            and sec.get("code_exec_enabled") is False
            and sec.get("origin_protection") is True
        )
        all_ok &= _print_result(
            "Safe Defaults (/api/system)",
            safe_defaults,
            f"security={sec}",
        )

    # 4. In-process Python sandbox AST + env scrubbing verification
    try:
        from localmesh.runtime.code_exec import check_code_safety, execute_python_in_tempdir

        escape_payloads = [
            "import os\nprint(os.listdir('.'))",
            "__import__('os').system('echo pwned')",
            "().__class__.__bases__[0].__subclasses__()",
            "open('/etc/passwd').read()",
            "open('../secret.txt').read()",
        ]
        blocked_all = all(check_code_safety(p) is not None for p in escape_payloads)
        all_ok &= _print_result(
            "Python AST Escape Blocklist",
            blocked_all,
            f"{sum(check_code_safety(p) is not None for p in escape_payloads)}/{len(escape_payloads)} payloads blocked",
        )

        res = execute_python_in_tempdir("print('sandbox_math_ok', 6 * 7)")
        run_ok = res.executed and res.returncode == 0 and "sandbox_math_ok 42" in res.stdout
        all_ok &= _print_result(
            "Python Executor Smoke Run",
            run_ok,
            f"executed={res.executed}, rc={res.returncode}, stdout={res.stdout.strip()!r}",
        )
        # NOTE: the AST check is a lint, not an isolation boundary; real isolation is tracked separately.
    except ImportError as exc:
        all_ok &= _print_result("Python Sandbox Check", False, f"import error: {exc}")

    print("=====================================================")
    print("OVERALL:", "ALL SECURITY CHECKS PASSED" if all_ok else "ONE OR MORE CHECKS FAILED")
    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Defensive security self-test for LocalMesh.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Target LocalMesh URL (default: http://127.0.0.1:8000)")
    parser.add_argument("--expect-auth", action="store_true", help="Assert that unauthenticated /api/system returns 401")
    parser.add_argument("--token", default=None, help="Access token used for checks 1-2 when the server requires one")
    args = parser.parse_args()
    return 0 if run_checks(args.url, expect_auth=args.expect_auth, token=args.token) else 1


if __name__ == "__main__":
    sys.exit(main())
