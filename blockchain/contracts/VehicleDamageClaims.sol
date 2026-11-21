// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/**
 * @title VehicleDamageClaims
 * @notice Tamper-evident on-chain insurance claim and damage assessment report verification.
 * Stores only cryptographic SHA-256 hashes and non-sensitive audit metadata.
 * Complies with strict privacy standards (no PII, no images, no policy numbers stored on-chain).
 */
contract VehicleDamageClaims {
    struct ClaimRecord {
        string claimId;
        string reportHash;
        uint256 timestamp;
        address registeredBy;
        bool exists;
    }

    // Mapping from unique Claim ID to ClaimRecord
    mapping(string => ClaimRecord) private _claims;

    // Track total registered claims
    uint256 public totalClaimsCount;

    // Contract deployer / Administrator address
    address public owner;

    // Events
    event ClaimRegistered(
        string indexed claimId,
        string reportHash,
        address indexed registeredBy,
        uint256 timestamp
    );

    event ClaimVerified(
        string indexed claimId,
        bool isValid,
        address indexed verifiedBy,
        uint256 timestamp
    );

    constructor() {
        owner = msg.sender;
    }

    /**
     * @notice Registers a new damage assessment claim with its SHA-256 report hash.
     * @param claimId Unique assessment / claim identifier (e.g. "CLM-2026-00042")
     * @param reportHash Cryptographic SHA-256 hash of the canonical report JSON
     */
    function registerClaim(string calldata claimId, string calldata reportHash) external {
        require(bytes(claimId).length > 0, "Claim ID cannot be empty");
        require(bytes(reportHash).length > 0, "Report hash cannot be empty");
        require(!_claims[claimId].exists, "DUPLICATE_CLAIM_REJECTED: Claim ID already registered on-chain");

        _claims[claimId] = ClaimRecord({
            claimId: claimId,
            reportHash: reportHash,
            timestamp: block.timestamp,
            registeredBy: msg.sender,
            exists: true
        });

        totalClaimsCount += 1;

        emit ClaimRegistered(claimId, reportHash, msg.sender, block.timestamp);
    }

    /**
     * @notice Verifies whether a provided report hash matches the tamper-evident on-chain record.
     * @param claimId Unique claim identifier
     * @param reportHash SHA-256 hash calculated from the report being verified
     * @return isValid True if the hash exactly matches the registered record
     * @return storedHash The original hash recorded at registration time
     * @return timestamp The block timestamp when the claim was registered
     * @return registeredBy The wallet address that registered the claim
     */
    function verifyClaim(
        string calldata claimId,
        string calldata reportHash
    ) external view returns (
        bool isValid,
        string memory storedHash,
        uint256 timestamp,
        address registeredBy
    ) {
        require(bytes(claimId).length > 0, "Claim ID cannot be empty");
        ClaimRecord memory record = _claims[claimId];
        require(record.exists, "CLAIM_NOT_FOUND: Claim ID does not exist on blockchain");

        bool matches = (keccak256(bytes(record.reportHash)) == keccak256(bytes(reportHash)));

        return (
            matches,
            record.reportHash,
            record.timestamp,
            record.registeredBy
        );
    }

    /**
     * @notice Retrieves the stored claim record.
     * @param claimId Unique claim identifier
     */
    function getClaim(
        string calldata claimId
    ) external view returns (
        string memory reportHash,
        uint256 timestamp,
        address registeredBy,
        bool exists
    ) {
        ClaimRecord memory record = _claims[claimId];
        return (
            record.reportHash,
            record.timestamp,
            record.registeredBy,
            record.exists
        );
    }

    /**
     * @notice Quick existence check for a Claim ID.
     */
    function isClaimRegistered(string calldata claimId) external view returns (bool) {
        return _claims[claimId].exists;
    }
}
