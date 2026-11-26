"""Optional Sepolia transaction helper for publishing an analysis digest."""

import hashlib
import os


SEPOLIA_CHAIN_ID = 11155111

CONTRACT_ABI = [
    {
        "inputs": [
            {
                "internalType": "bytes32",
                "name": "contentHash",
                "type": "bytes32",
            },
            {
                "internalType": "string",
                "name": "summary",
                "type": "string",
            },
        ],
        "name": "recordDecision",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function",
    }
]


def log_analysis(results_path):
    """Submit the SHA-256 digest of the results CSV to the configured Sepolia contract."""
    rpc_url = os.environ.get("SEPOLIA_RPC_URL")
    private_key = os.environ.get("SEPOLIA_PRIVATE_KEY")
    contract_address = os.environ.get("SEPOLIA_CONTRACT_ADDRESS")

    missing = [
        name
        for name, value in (
            ("SEPOLIA_RPC_URL", rpc_url),
            ("SEPOLIA_PRIVATE_KEY", private_key),
            ("SEPOLIA_CONTRACT_ADDRESS", contract_address),
        )
        if not value
    ]

    if missing:
        raise RuntimeError(
            "Configure these environment variables locally before logging: "
            + ", ".join(missing)
        )

    from web3 import Web3

    web3 = Web3(
        Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": 30})
    )

    if not web3.is_connected():
        raise ConnectionError("Could not connect to the configured Sepolia RPC endpoint.")

    if web3.eth.chain_id != SEPOLIA_CHAIN_ID:
        raise RuntimeError("The configured RPC endpoint is not connected to Ethereum Sepolia.")

    if not web3.is_address(contract_address):
        raise ValueError("SEPOLIA_CONTRACT_ADDRESS is not a valid Ethereum address.")

    account = web3.eth.account.from_key(private_key)
    contract = web3.eth.contract(
        address=web3.to_checksum_address(contract_address),
        abi=CONTRACT_ABI,
    )

    with open(results_path, "rb") as handle:
        digest = hashlib.sha256(handle.read()).digest()

    content_hash = "0x" + digest.hex()
    summary = "Stock/ETF analysis results; SHA-256 digest anchors the exported CSV."

    function = contract.functions.recordDecision(content_hash, summary)
    nonce = web3.eth.get_transaction_count(account.address, "pending")
    gas = function.estimate_gas({"from": account.address})

    transaction = function.build_transaction(
        {
            "from": account.address,
            "nonce": nonce,
            "chainId": SEPOLIA_CHAIN_ID,
            "gas": gas + gas // 5,
            "gasPrice": web3.eth.gas_price,
        }
    )

    signed = account.sign_transaction(transaction)
    raw_transaction = getattr(signed, "raw_transaction", None)

    if raw_transaction is None:
        raw_transaction = signed.rawTransaction

    tx_hash = web3.eth.send_raw_transaction(raw_transaction)
    receipt = web3.eth.wait_for_transaction_receipt(tx_hash, timeout=180)

    if receipt.status != 1:
        raise RuntimeError(f"Sepolia rejected the transaction: {tx_hash.hex()}")

    return tx_hash.hex()
