const hre = require("hardhat");
const fs = require("fs");
const path = require("path");

async function main() {
  console.log("==================================================");
  console.log("DEPLOYING VEHICLEDAMAGECLAIMS SMART CONTRACT");
  console.log("==================================================");

  const [deployer] = await hre.ethers.getSigners();
  console.log("Deploying with account:", deployer.address);

  const balance = await hre.ethers.provider.getBalance(deployer.address);
  console.log("Account balance:", hre.ethers.formatEther(balance), "ETH");

  const VehicleDamageClaims = await hre.ethers.getContractFactory("VehicleDamageClaims");
  console.log("Deploying contract...");
  const contract = await VehicleDamageClaims.deploy({ gasLimit: 3000000 });
  await contract.waitForDeployment();

  const contractAddress = await contract.getAddress();
  const deploymentTx = contract.deploymentTransaction();
  const txReceipt = deploymentTx ? await deploymentTx.wait() : null;

  console.log("Contract deployed successfully!");
  console.log("  Contract Address:", contractAddress);
  console.log("  Transaction Hash:", deploymentTx ? deploymentTx.hash : "N/A");
  console.log("  Block Number:    ", txReceipt ? txReceipt.blockNumber : "N/A");

  // Read ABI
  const artifactPath = path.join(
    __dirname,
    "../artifacts/contracts/VehicleDamageClaims.sol/VehicleDamageClaims.json"
  );
  let abi = [];
  if (fs.existsSync(artifactPath)) {
    const artifact = JSON.parse(fs.readFileSync(artifactPath, "utf8"));
    abi = artifact.abi;
  }

  // Save to config/contract_config.json
  const configDir = path.join(__dirname, "../config");
  if (!fs.existsSync(configDir)) {
    fs.mkdirSync(configDir, { recursive: true });
  }

  const configPath = path.join(configDir, "contract_config.json");
  const contractConfig = {
    contractName: "VehicleDamageClaims",
    contractAddress: contractAddress,
    network: hre.network.name,
    chainId: hre.network.config.chainId || 31337,
    deployerAddress: deployer.address,
    transactionHash: deploymentTx ? deploymentTx.hash : null,
    blockNumber: txReceipt ? txReceipt.blockNumber : 1,
    deployedAt: new Date().toISOString(),
    rpcUrl: hre.network.name === "localhost" ? "http://127.0.0.1:8545" : "http://127.0.0.1:8545",
    abi: abi,
  };

  fs.writeFileSync(configPath, JSON.stringify(contractConfig, null, 2), "utf8");
  console.log("Saved contract configuration to:", configPath);
  console.log("==================================================");

  return contractConfig;
}

main()
  .then(() => process.exit(0))
  .catch((error) => {
    console.error("Deployment failed:", error);
    process.exit(1);
  });
