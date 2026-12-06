"""
Blockchain Service Layer for Vehicle Damage Claims.
Communicates with Ethereum JSON-RPC nodes (e.g., Hardhat local node)
using standard RPC requests and eth-abi serialization.
Provides resilient error handling for network disconnection, reverts, and duplicate rejections.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import requests

try:
    import eth_abi
    from eth_utils import function_signature_to_4byte_selector
except ImportError:
    eth_abi = None
    function_signature_to_4byte_selector = None

logger = logging.getLogger("blockchain_service")
logging.basicConfig(level=logging.INFO)

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "contract_config.json"


class BlockchainService:
    def __init__(self, rpc_url: Optional[str] = None, config_path: Optional[Path] = None):
        self.config_path = config_path or CONFIG_PATH
        self.config = self._load_config()
        self.rpc_url = rpc_url or self.config.get("rpcUrl", "http://127.0.0.1:8545")
        self.contract_address = self.config.get("contractAddress", "")
        self.deployer_address = self.config.get("deployerAddress", "")
        self.chain_id = self.config.get("chainId", 31337)
        self.network_name = self.config.get("network", "hardhat")
        self.timeout = 5.0  # RPC timeout in seconds

    def _load_config(self) -> Dict[str, Any]:
        """Loads deployed contract configuration and ABI."""
        if self.config_path.exists():
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Could not parse contract config at {self.config_path}: {e}")
        return {}

    def _rpc_call(self, method: str, params: list, timeout: Optional[float] = None) -> Tuple[bool, Any]:
        """Executes a JSON-RPC request to the Ethereum node."""
        payload = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
            "id": 1,
        }
        try:
            resp = requests.post(
                self.rpc_url,
                json=payload,
                timeout=timeout or self.timeout,
                headers={"Content-Type": "application/json"}
            )
            if resp.status_code != 200:
                return False, f"HTTP Error {resp.status_code}: {resp.text}"
            data = resp.json()
            if "error" in data:
                return False, data["error"].get("message", str(data["error"]))
            return True, data.get("result")
        except requests.exceptions.RequestException as e:
            return False, f"ConnectionError: {str(e)}"

    def check_connection(self) -> Dict[str, Any]:
        """Verifies connectivity to Ethereum JSON-RPC node and contract deployment status."""
        ok, res = self._rpc_call("eth_blockNumber", [], timeout=0.6)
        if not ok:
            return {
                "connected": False,
                "error": res,
                "rpcUrl": self.rpc_url,
                "contractAddress": self.contract_address,
                "network": "Offline / Disconnected",
            }

        block_number = int(res, 16) if isinstance(res, str) else 0

        # Check contract code at address
        code_ok, code_res = self._rpc_call("eth_getCode", [self.contract_address, "latest"])
        contract_deployed = code_ok and isinstance(code_res, str) and len(code_res) > 4

        return {
            "connected": True,
            "network": f"{self.network_name} (Chain ID {self.chain_id})",
            "blockNumber": block_number,
            "contractAddress": self.contract_address,
            "contractDeployed": contract_deployed,
            "deployerAddress": self.deployer_address,
            "rpcUrl": self.rpc_url,
        }

    def is_claim_registered(self, claim_id: str) -> Tuple[bool, Optional[bool]]:
        """
        Calls isClaimRegistered(string) on-chain.
        Returns (success_rpc, is_registered).
        """
        if not eth_abi:
            return False, None

        selector = function_signature_to_4byte_selector("isClaimRegistered(string)")
        calldata = "0x" + selector.hex() + eth_abi.encode(["string"], [claim_id]).hex()

        ok, res = self._rpc_call("eth_call", [{"to": self.contract_address, "data": calldata}, "latest"])
        if not ok:
            return False, None

        try:
            raw_bytes = bytes.fromhex(res[2:] if res.startswith("0x") else res)
            decoded = eth_abi.decode(["bool"], raw_bytes)
            return True, bool(decoded[0])
        except Exception as e:
            logger.error(f"Error decoding isClaimRegistered output: {e}")
            return False, None

    def register_claim(self, claim_id: str, report_hash: str) -> Dict[str, Any]:
        """
        Registers a new assessment claim report hash on-chain.
        Prevents duplicates and returns transaction receipt details.
        """
        if not eth_abi:
            return {"success": False, "error": "eth_abi library missing", "code": "DEPENDENCY_ERROR"}

        # 1. Connection check
        conn = self.check_connection()
        if not conn.get("connected"):
            return {
                "success": False,
                "error": f"Blockchain network disconnected: {conn.get('error')}",
                "code": "CONNECTION_ERROR",
            }

        # 2. Duplicate check
        ok_dup, is_dup = self.is_claim_registered(claim_id)
        if ok_dup and is_dup:
            return {
                "success": False,
                "error": f"Claim ID '{claim_id}' is already registered on the blockchain.",
                "code": "DUPLICATE_CLAIM_REJECTED",
                "claim_id": claim_id,
            }

        # 3. Ensure deployer account has balance or fetch available accounts
        sender = self.deployer_address
        if not sender:
            ok_acc, accounts = self._rpc_call("eth_accounts", [])
            if ok_acc and accounts:
                sender = accounts[0]
            else:
                return {"success": False, "error": "No Ethereum account available for transaction signing", "code": "NO_ACCOUNT"}

        # 4. Prepare calldata
        selector = function_signature_to_4byte_selector("registerClaim(string,string)")
        calldata = "0x" + selector.hex() + eth_abi.encode(["string", "string"], [claim_id, report_hash]).hex()

        tx_payload = {
            "from": sender,
            "to": self.contract_address,
            "data": calldata,
            "gas": hex(500000),
        }

        ok_tx, tx_res = self._rpc_call("eth_sendTransaction", [tx_payload])
        if not ok_tx:
            error_msg = str(tx_res)
            if "DUPLICATE_CLAIM_REJECTED" in error_msg:
                return {
                    "success": False,
                    "error": f"Duplicate claim rejected: {claim_id}",
                    "code": "DUPLICATE_CLAIM_REJECTED",
                    "claim_id": claim_id,
                }
            return {
                "success": False,
                "error": f"Transaction failed: {error_msg}",
                "code": "TRANSACTION_FAILED",
            }

        tx_hash = tx_res

        # 5. Fetch receipt
        ok_rcpt, receipt = self._rpc_call("eth_getTransactionReceipt", [tx_hash])
        block_num = int(receipt.get("blockNumber", "0x0"), 16) if ok_rcpt and receipt else 0
        gas_used = int(receipt.get("gasUsed", "0x0"), 16) if ok_rcpt and receipt else 0

        # Query block timestamp
        block_ts = None
        if block_num > 0:
            ok_blk, blk = self._rpc_call("eth_getBlockByNumber", [hex(block_num), False])
            if ok_blk and blk and "timestamp" in blk:
                block_ts = int(blk["timestamp"], 16)

        return {
            "success": True,
            "claim_id": claim_id,
            "report_hash": report_hash,
            "tx_hash": tx_hash,
            "block_number": block_num,
            "gas_used": gas_used,
            "registered_by": sender,
            "timestamp": block_ts,
            "status": "REGISTERED_ON_CHAIN",
        }

    def get_claim(self, claim_id: str) -> Dict[str, Any]:
        """
        Calls getClaim(string) on-chain to retrieve registered hash and audit metadata.
        """
        if not eth_abi:
            return {"exists": False, "error": "eth_abi library missing", "code": "CONNECTION_ERROR"}

        conn = self.check_connection()
        if not conn.get("connected"):
            return {
                "exists": False,
                "error": f"Blockchain network disconnected: {conn.get('error')}",
                "code": "CONNECTION_ERROR",
            }

        selector = function_signature_to_4byte_selector("getClaim(string)")
        calldata = "0x" + selector.hex() + eth_abi.encode(["string"], [claim_id]).hex()

        ok, res = self._rpc_call("eth_call", [{"to": self.contract_address, "data": calldata}, "latest"])
        if not ok:
            return {"exists": False, "error": str(res), "code": "RPC_ERROR"}

        try:
            raw_bytes = bytes.fromhex(res[2:] if res.startswith("0x") else res)
            stored_hash, timestamp, registered_by, exists = eth_abi.decode(
                ["string", "uint256", "address", "bool"], raw_bytes
            )
            return {
                "exists": bool(exists),
                "claim_id": claim_id,
                "report_hash": stored_hash,
                "timestamp": timestamp,
                "registered_by": registered_by,
            }
        except Exception as e:
            return {"exists": False, "error": f"Decoding error: {e}", "code": "DECODE_ERROR"}

    def verify_claim(self, claim_id: str, report_hash: str) -> Dict[str, Any]:
        """
        Verifies whether a candidate report hash matches the immutable on-chain record.
        Returns verification outcome: VERIFIED_MATCH, TAMPER_DETECTED, or CLAIM_NOT_FOUND.
        """
        record = self.get_claim(claim_id)
        if record.get("code") in ["CONNECTION_ERROR", "DEPENDENCY_ERROR", "RPC_ERROR"]:
            return {
                "is_valid": False,
                "status": "CONNECTION_ERROR",
                "color": "GRAY",
                "message": "Blockchain network unreachable.",
                "error": record.get("error"),
            }

        if not record.get("exists"):
            return {
                "is_valid": False,
                "status": "CLAIM_NOT_FOUND",
                "color": "YELLOW",
                "message": f"Claim ID '{claim_id}' was not found on the blockchain ledger.",
                "claim_id": claim_id,
            }

        stored_hash = record.get("report_hash", "").strip().lower()
        candidate_hash = report_hash.strip().lower()

        # Normalize 0x prefix for robust comparison
        if not stored_hash.startswith("0x"):
            stored_hash = "0x" + stored_hash
        if not candidate_hash.startswith("0x"):
            candidate_hash = "0x" + candidate_hash

        is_match = stored_hash == candidate_hash

        if is_match:
            return {
                "is_valid": True,
                "status": "VERIFIED_MATCH",
                "color": "GREEN",
                "message": "Assessment Report Authenticity Verified by Blockchain. Hash matches immutable ledger.",
                "claim_id": claim_id,
                "stored_hash": stored_hash,
                "submitted_hash": candidate_hash,
                "timestamp": record.get("timestamp"),
                "registered_by": record.get("registered_by"),
            }
        else:
            return {
                "is_valid": False,
                "status": "TAMPER_DETECTED",
                "color": "RED",
                "message": "TAMPER DETECTED: Report hash does NOT match the immutable on-chain record! One or more protected fields have been altered.",
                "claim_id": claim_id,
                "stored_hash": stored_hash,
                "submitted_hash": candidate_hash,
                "timestamp": record.get("timestamp"),
                "registered_by": record.get("registered_by"),
            }
