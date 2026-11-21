const assert = require("assert");
const { ethers } = require("hardhat");

describe("VehicleDamageClaims Smart Contract - Insurance Report Verification", function () {
  let contract;
  let owner;
  let surveyor;

  const validClaimId = "CLM-2026-A1B2C3D4";
  const originalReportHash = "0x" + "a".repeat(64);
  const tamperedReportHash = "0x" + "b".repeat(64);

  beforeEach(async function () {
    [owner, surveyor] = await ethers.getSigners();
    const VehicleDamageClaims = await ethers.getContractFactory("VehicleDamageClaims");
    contract = await VehicleDamageClaims.deploy();
    await contract.waitForDeployment();
  });

  it("1. Successfully registers an authentic assessment report hash", async function () {
    const tx = await contract.connect(surveyor).registerClaim(validClaimId, originalReportHash);
    const receipt = await tx.wait();

    assert.strictEqual(receipt.status, 1, "Transaction should succeed");
    const count = await contract.totalClaimsCount();
    assert.strictEqual(count, 1n, "Total claims count should be 1");
  });

  it("2. Successfully verifies an unchanged authentic report (Hash Match)", async function () {
    await contract.connect(surveyor).registerClaim(validClaimId, originalReportHash);

    const [isValid, storedHash, timestamp, registeredBy] = await contract.verifyClaim(validClaimId, originalReportHash);

    assert.strictEqual(isValid, true, "Report should be verified valid");
    assert.strictEqual(storedHash, originalReportHash, "Stored hash should match original");
    assert.strictEqual(registeredBy, surveyor.address, "Registered address should match surveyor");
    assert.ok(timestamp > 0n, "Timestamp should be positive");
  });

  it("3. Detects a modified / tampered report and rejects verification (Hash Mismatch)", async function () {
    await contract.connect(surveyor).registerClaim(validClaimId, originalReportHash);

    const [isValid, storedHash] = await contract.verifyClaim(validClaimId, tamperedReportHash);

    assert.strictEqual(isValid, false, "Modified report should fail verification");
    assert.strictEqual(storedHash, originalReportHash, "Stored hash should remain original");
  });

  it("4. Rejects verification for an invalid or non-existent report ID", async function () {
    const nonExistentId = "CLM-2026-UNKNOWN";

    try {
      await contract.verifyClaim(nonExistentId, originalReportHash);
      assert.fail("Should have reverted");
    } catch (err) {
      assert.ok(err.message.includes("CLAIM_NOT_FOUND"), `Expected CLAIM_NOT_FOUND, got: ${err.message}`);
    }
  });

  it("5. Rejects duplicate report registration with the same ID", async function () {
    await contract.connect(surveyor).registerClaim(validClaimId, originalReportHash);

    try {
      await contract.connect(surveyor).registerClaim(validClaimId, originalReportHash);
      assert.fail("Should have reverted");
    } catch (err) {
      assert.ok(err.message.includes("DUPLICATE_CLAIM_REJECTED"), `Expected DUPLICATE_CLAIM_REJECTED, got: ${err.message}`);
    }
  });

  it("6. Rejects empty claim IDs and empty hashes", async function () {
    try {
      await contract.registerClaim("", originalReportHash);
      assert.fail("Should have reverted on empty ID");
    } catch (err) {
      assert.ok(err.message.includes("Claim ID cannot be empty"));
    }

    try {
      await contract.registerClaim("CLM-VALID", "");
      assert.fail("Should have reverted on empty hash");
    } catch (err) {
      assert.ok(err.message.includes("Report hash cannot be empty"));
    }
  });

  it("7. Ensures privacy compliance: no PII or policy data stored on-chain", async function () {
    await contract.connect(surveyor).registerClaim(validClaimId, originalReportHash);
    const [storedHash, timestamp, registeredBy, exists] = await contract.getClaim(validClaimId);

    assert.strictEqual(exists, true, "Record should exist");
    assert.strictEqual(storedHash, originalReportHash, "Only SHA-256 hash stored");
    assert.strictEqual(storedHash.length, 66, "Hash length must be 66 characters");
    assert.strictEqual(registeredBy, surveyor.address, "Surveyor address recorded");
  });
});
