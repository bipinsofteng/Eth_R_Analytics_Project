"""Ethereum JSON-RPC client and block-metrics helpers.

The live client fetches recent Ethereum blocks. If the RPC endpoint is
unavailable, callers can use generate_sample_blocks() for offline demos.
"""

import json
import math
import random
import time
import urllib.error
import urllib.request


DEFAULT_RPC = "https://ethereum-rpc.publicnode.com"

COLUMNS = [
    "block",
    "timestamp",
    "tx_count",
    "gas_used",
    "gas_limit",
    "utilization_pct",
    "base_fee_gwei",
    "block_time_s",
]


class EthereumLedgerClient:
    def __init__(self, rpc_url=DEFAULT_RPC, timeout=20):
        self.rpc_url = rpc_url
        self.timeout = timeout

    def _post(self, payload):
        req = urllib.request.Request(
            self.rpc_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "User-Agent": "eth-r-analytics/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            raise ConnectionError(
                f"RPC endpoint returned HTTP {exc.code}; it may be blocked "
                "by a proxy/firewall. Try another RPC URL or use offline sample data."
            ) from exc
        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise ConnectionError(
                "RPC endpoint did not return JSON (possibly a proxy block page). "
                "Try another RPC URL or use offline sample data."
            ) from exc

    def _call(self, method, params):
        resp = self._post(
            {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        )
        if "error" in resp:
            raise RuntimeError(f"RPC error in {method}: {resp['error']}")
        return resp["result"]

    def latest_block_number(self):
        return int(self._call("eth_blockNumber", []), 16)

    def _get_blocks_batch(self, numbers):
        payload = [
            {
                "jsonrpc": "2.0",
                "id": n,
                "method": "eth_getBlockByNumber",
                "params": [hex(n), False],
            }
            for n in numbers
        ]
        resp = self._post(payload)
        if not isinstance(resp, list):
            raise RuntimeError("Batch requests not supported by this RPC endpoint")
        blocks = []
        for item in resp:
            if "error" in item or item.get("result") is None:
                raise RuntimeError(f"Batch item failed: {item.get('error')}")
            blocks.append(item["result"])
        return blocks

    def get_blocks(self, count, progress=None):
        """Fetch recent blocks and return rows of block-level metrics."""
        if count < 1:
            raise ValueError("count must be at least 1")

        latest = self.latest_block_number()
        # One extra block is fetched so every output row has a block_time_s.
        numbers = list(range(max(0, latest - count), latest + 1))
        raw = []
        chunk = 10

        for i in range(0, len(numbers), chunk):
            part = numbers[i : i + chunk]
            try:
                raw.extend(self._get_blocks_batch(part))
            except Exception:
                # Fall back to individual requests if batch RPC is unsupported.
                for n in part:
                    raw.append(
                        self._call("eth_getBlockByNumber", [hex(n), False])
                    )
            if progress:
                progress(min(i + len(part), len(numbers)), len(numbers))

        raw.sort(key=lambda b: int(b["number"], 16))
        return _to_rows(raw)


def _to_rows(raw_blocks):
    rows = []
    prev_ts = None

    for b in raw_blocks:
        ts = int(b["timestamp"], 16)
        gas_used = int(b["gasUsed"], 16)
        gas_limit = int(b["gasLimit"], 16)
        base_fee = int(b.get("baseFeePerGas") or "0x0", 16) / 1e9

        if prev_ts is not None:
            rows.append(
                {
                    "block": int(b["number"], 16),
                    "timestamp": ts,
                    "tx_count": len(b.get("transactions", [])),
                    "gas_used": gas_used,
                    "gas_limit": gas_limit,
                    "utilization_pct": (
                        round(100.0 * gas_used / gas_limit, 4)
                        if gas_limit
                        else 0.0
                    ),
                    "base_fee_gwei": round(base_fee, 6),
                    "block_time_s": ts - prev_ts,
                }
            )
        prev_ts = ts

    return rows


def generate_sample_blocks(count, seed=None):
    """Synthetic but realistic-looking Ethereum blocks for offline demos."""
    if count < 1:
        raise ValueError("count must be at least 1")

    rng = random.Random(seed)
    block = 21_000_000
    ts = int(time.time()) - 12 * count
    base_fee = 15.0
    gas_limit = 30_000_000
    rows = []

    for i in range(count):
        util = min(
            1.0,
            max(0.05, rng.gauss(0.5, 0.18) + 0.1 * math.sin(i / 8)),
        )
        gas_used = int(gas_limit * util)
        tx_count = max(1, int(gas_used / rng.uniform(90_000, 140_000)))
        block_time = 12 if rng.random() > 0.03 else 24  # occasional missed slot

        # EIP-1559: base fee moves up to 12.5% toward the 50% gas target.
        base_fee = max(0.5, base_fee * (1 + 0.125 * (util - 0.5) / 0.5))
        ts += block_time
        block += 1

        rows.append(
            {
                "block": block,
                "timestamp": ts,
                "tx_count": tx_count,
                "gas_used": gas_used,
                "gas_limit": gas_limit,
                "utilization_pct": round(100 * util, 4),
                "base_fee_gwei": round(base_fee, 6),
                "block_time_s": block_time,
            }
        )

    return rows
