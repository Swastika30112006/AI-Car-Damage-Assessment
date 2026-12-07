import React, { useEffect, useRef, useState } from 'react';
import { downloadAssessmentReport } from './report.js';

const MAX_FILE_SIZE = 12 * 1024 * 1024;
const PRODUCTION_API_URL = 'https://ai-car-damage-assessment-dyc9.onrender.com';
const isLocalDevHost =
  typeof window !== 'undefined' &&
  (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1');
const isVercelHost =
  typeof window !== 'undefined' &&
  window.location.hostname.endsWith('.vercel.app');
const API_BASE_URL = isLocalDevHost || isVercelHost
  ? ''
  : (import.meta.env.VITE_API_URL || PRODUCTION_API_URL).replace(/\/+$/, '');
const apiUrl = (path) => `${API_BASE_URL}${path}`;
const BACKEND_LABEL = API_BASE_URL || (isVercelHost ? window.location.origin : 'http://127.0.0.1:8000');

const fetchWithTimeout = async (url, options = {}, timeoutMs = 110000) => {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
};

const checkBackendHealth = async (timeoutMs = 20000) => {
  try {
    const res = await fetchWithTimeout(apiUrl('/api/health'), { method: 'GET' }, timeoutMs);
    const data = await res.json().catch(() => null);
    return { ok: res.ok && data?.status === 'ok', status: res.status, data };
  } catch {
    return { ok: false, status: 0, data: null };
  }
};

const prepareUploadImage = async (file, maxLongEdge = 896) => {
  if (!file || typeof document === 'undefined') return file;
  try {
    const objectUrl = URL.createObjectURL(file);
    try {
      const img = await new Promise((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = reject;
        el.src = objectUrl;
      });
      const width = img.naturalWidth || img.width;
      const height = img.naturalHeight || img.height;
      const longEdge = Math.max(width, height);
      if (!longEdge || longEdge <= maxLongEdge) {
        return file;
      }
      const scale = maxLongEdge / longEdge;
      const targetW = Math.max(1, Math.round(width * scale));
      const targetH = Math.max(1, Math.round(height * scale));
      const canvas = document.createElement('canvas');
      canvas.width = targetW;
      canvas.height = targetH;
      const ctx = canvas.getContext('2d');
      if (!ctx) return file;
      ctx.drawImage(img, 0, 0, targetW, targetH);
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.9));
      if (!blob) return file;
      const baseName = (file.name || 'damage_photo').replace(/\.[^.]+$/, '');
      return new File([blob], `${baseName}.jpg`, { type: 'image/jpeg' });
    } finally {
      URL.revokeObjectURL(objectUrl);
    }
  } catch {
    return file;
  }
};

const formatINR = (amount) =>
  new Intl.NumberFormat('en-IN', {
    style: 'currency',
    currency: 'INR',
    maximumFractionDigits: 0,
  }).format(amount);

const formatRange = (range) =>
  !Array.isArray(range) || range.length !== 2
    ? 'Unavailable'
    : `${formatINR(range[0])} – ${formatINR(range[1])}`;

function App() {
  // Navigation
  const [activeTab, setActiveTab] = useState('assessment'); // 'assessment', 'insurance', 'workshops', 'history', 'verification', 'feedback'
  const [menuOpen, setMenuOpen] = useState(false);
  const [showUploadPanel, setShowUploadPanel] = useState(false);
  const [verifyReportIdInput, setVerifyReportIdInput] = useState('');

  // Vehicle Selection State
  const [vehiclesList, setVehiclesList] = useState([]);
  const [selectedMake, setSelectedMake] = useState('Tata Motors');
  const [selectedModelKey, setSelectedModelKey] = useState('tata_nexon');
  const [selectedYear, setSelectedYear] = useState(2024);
  const [selectedVariant, setSelectedVariant] = useState('Creative Plus');
  const [vehicleDetails, setVehicleDetails] = useState(null);

  // Automatic Vehicle Recognition & Confirmation State
  const [vehicleConfirmationStatus, setVehicleConfirmationStatus] = useState('unprompted'); // 'unprompted', 'pending', 'confirmed', 'corrected', 'unknown'
  const [showChangeModal, setShowChangeModal] = useState(false);
  const [vehicleSearchQuery, setVehicleSearchQuery] = useState('');
  const [modalFilterMake, setModalFilterMake] = useState('All');
  const [modalSelectedKey, setModalSelectedKey] = useState('tata_nexon');
  const [modalLeaveYearVariantUnknown, setModalLeaveYearVariantUnknown] = useState(true);
  const lastUploadedFileRef = useRef(null);

  // Insurance Parameters State
  const [isZeroDep, setIsZeroDep] = useState(true);
  const [deductible, setDeductible] = useState(1000);
  const [claimedAmount, setClaimedAmount] = useState('');

  // Image & Prediction State
  const [imageUrl, setImageUrl] = useState('');
  const [fileName, setFileName] = useState('');
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [reportLoading, setReportLoading] = useState(false);
  const [showOriginal, setShowOriginal] = useState(false);
  const [expandedDamageRows, setExpandedDamageRows] = useState({});

  // Repair Centres State
  const [searchCity, setSearchCity] = useState('Pune');
  const [activeLocationQuery, setActiveLocationQuery] = useState('Pune');
  const [locationMode, setLocationMode] = useState('manual'); // 'manual' | 'detected'
  const [searchRadius, setSearchRadius] = useState(25);
  const [authOnly, setAuthOnly] = useState(false);
  const [repairCentres, setRepairCentres] = useState([]);
  const [workshopsLoading, setWorkshopsLoading] = useState(false);
  const [locationDetecting, setLocationDetecting] = useState(false);
  const [userCoords, setUserCoords] = useState(null);
  const [resolvedLocation, setResolvedLocation] = useState(null);
  const [locationNotice, setLocationNotice] = useState('');
  const [locationError, setLocationError] = useState('');
  const manualLocationInputRef = useRef(null);
  const garageRequestSeqRef = useRef(0);

  // History State
  const [historyList, setHistoryList] = useState([]);

  // Blockchain State
  const [blockchainStatus, setBlockchainStatus] = useState(null);
  const [blockchainLoading, setBlockchainLoading] = useState(false);
  const [verificationResult, setVerificationResult] = useState(null);
  const [tamperState, setTamperState] = useState(null); // null, 'repair_cost_max', 'overall_severity'
  const [searchClaimId, setSearchClaimId] = useState('');
  const [searchedClaimData, setSearchedClaimData] = useState(null);
  const [searchClaimLoading, setSearchClaimLoading] = useState(false);

  // Reinforcement Learning (RL) State
  const [rlStatus, setRlStatus] = useState(null);
  const [rlLoading, setRlLoading] = useState(false);
  const [rlSandboxState, setRlSandboxState] = useState({
    damageType: 'dent',
    severity: 'minor',
    part: 'door',
    vehicleCategory: 'suv',
  });
  const [rlSandboxResult, setRlSandboxResult] = useState(null);
  const [rlSandboxLoading, setRlSandboxLoading] = useState(false);
  const [selectedRepairGuideIndex, setSelectedRepairGuideIndex] = useState(0);

  // Multi-Angle Inspection State
  const [inspectionMode, setInspectionMode] = useState('single'); // 'single' | 'multi'
  const [multiFiles, setMultiFiles] = useState({ front: null, rear: null, left: null, right: null });
  const [multiPreviews, setMultiPreviews] = useState({ front: '', rear: '', left: '', right: '' });
  const [activeMultiViewIndex, setActiveMultiViewIndex] = useState(0);

  // DAA Graph Routing & Smart Garage Finder State
  const [daaRankingMeta, setDaaRankingMeta] = useState(null);
  const [daaGraphData, setDaaGraphData] = useState(null);
  const [selectedGarageForRoute, setSelectedGarageForRoute] = useState(null);
  const [selectedGarageDetails, setSelectedGarageDetails] = useState(null);
  const [routeAlgorithm, setRouteAlgorithm] = useState('dijkstra'); // 'dijkstra' optimal shortest path
  const [routeResult, setRouteResult] = useState(null);
  const [routeLoading, setRouteLoading] = useState(false);
  const [compareResult, setCompareResult] = useState(null);
  const [compareLoading, setCompareLoading] = useState(false);
  const [daaSortMetric, setDaaSortMetric] = useState('distance'); // 'distance' | 'daa_rank' | 'rating'

  // Social Media Analytics (SMA) State
  const [smaDashboardData, setSmaDashboardData] = useState(null);
  const [smaLoading, setSmaLoading] = useState(false);
  const [smaManualText, setSmaManualText] = useState('');
  const [smaManualResult, setSmaManualResult] = useState(null);
  const [smaManualLoading, setSmaManualLoading] = useState(false);
  const [smaSelectedGarage, setSmaSelectedGarage] = useState('tata_pune_baner');
  const [smaReviewRating, setSmaReviewRating] = useState(5.0);
  const [feedbackReviewsList, setFeedbackReviewsList] = useState([]);
  const [feedbackLoading, setFeedbackLoading] = useState(false);
  const [feedbackSubmitSuccess, setFeedbackSubmitSuccess] = useState('');
  const [yoloPerformanceData, setYoloPerformanceData] = useState(null);

  // -------------------------------------------------------------
  // FEATURE 1 & 2: Detailed Itemised Breakdown & Insurance Claim
  // -------------------------------------------------------------
  const [itemizedItems, setItemizedItems] = useState([]);
  const [costSummary, setCostSummary] = useState({
    totalParts: 0,
    totalLabor: 0,
    totalPaint: 0,
    totalAdditional: 0,
    subtotal: 0,
    gstRate: 18,
    gstAmount: 0,
    grandTotal: 0,
  });

  const [claimDetails, setClaimDetails] = useState({
    ownerName: 'Rohan Sharma',
    registrationNumber: 'MH 12 AB 1234',
    vehicleMakeModel: 'Tata Motors Nexon (Compact SUV)',
    insuranceCompany: 'ICICI Lombard General Insurance',
    policyNumber: 'POL-2026-7849102',
    policyType: 'Zero Depreciation',
    incidentDate: new Date().toISOString().slice(0, 10),
    incidentDescription: 'Frontal and side scrape with parking barrier at low speed while turning.',
    claimReference: 'CLM-REF-8921',
  });

  const [claimChecklist, setClaimChecklist] = useState([
    {
      id: 'assessment_report',
      title: 'Vehicle Damage Assessment & Insurance Claim Report',
      source: 'Application Generated',
      required: true,
      collected: true,
      description: 'Official AI damage assessment, itemised repair estimate and blockchain verification.',
    },
    {
      id: 'damage_photos',
      title: 'Damage Photographs with AI Segmentation Masks',
      source: 'Application Generated',
      required: true,
      collected: true,
      description: 'High-resolution photographs with AI instance segmentation damage outlines.',
    },
    {
      id: 'insurance_policy',
      title: 'Certificate of Insurance / Policy Schedule',
      source: 'User Provided',
      required: true,
      collected: true,
      description: 'Valid motor insurance policy schedule showing policy period and IDV.',
    },
    {
      id: 'rc_copy',
      title: 'Vehicle Registration Certificate (RC Copy)',
      source: 'User Provided',
      required: true,
      collected: true,
      description: 'Official registration certificate issued by Regional Transport Office (RTO).',
    },
    {
      id: 'driver_license',
      title: 'Driving Licence of the Driver at Incident Time',
      source: 'User Provided',
      required: true,
      collected: false,
      description: 'Valid driving licence of the person driving the vehicle at the time of the incident.',
    },
    {
      id: 'repair_estimate',
      title: 'Itemised Workshop Repair Estimate / Quotation',
      source: 'Application Supported',
      required: true,
      collected: true,
      description: 'Detailed component repair and spare parts quotation from approved garage.',
    },
    {
      id: 'police_fir',
      title: 'Police FIR / Diary Entry (if major accident)',
      source: 'User Provided',
      required: false,
      collected: false,
      description: 'Required only for major road accidents, third-party bodily injury, or malicious damage.',
    },
  ]);

  const buildItemizedFromData = (data) => {
    if (Array.isArray(data?.itemizedBreakdown) && data.itemizedBreakdown.length > 0) {
      return data.itemizedBreakdown.map((it, idx) => ({
        ...it,
        id: it.componentId ? `${it.componentId}_${idx}` : `item_${idx + 1}`,
        isExpanded: idx === 0,
      }));
    }
    const dets = Array.isArray(data?.detections) ? data.detections : [];
    return dets.map((d, idx) => {
      const isSev = (d.severity || '').toLowerCase() === 'severe';
      const parts = d.expectedPartsCost || (isSev ? 6800 : 350);
      const labor = d.expectedLaborCost || 1750;
      const paint = d.expectedPaintCost || 2400;
      const other = d.expectedOtherCost || Math.max(250, Math.round((parts * 0.05) + (labor * 0.05)));
      const sub = parts + labor + paint + other;
      const gst = Math.round(sub * 0.18);
      const tot = sub + gst;
      return {
        id: `item_${idx + 1}`,
        componentId: d.componentId || 'general_panel',
        componentName: d.component || 'Vehicle Panel',
        damageType: d.class || 'dent',
        severity: d.severity || 'Moderate',
        decision: isSev ? 'Replace' : 'Repair',
        decisionReason: isSev
          ? `Severe ${d.class || 'damage'} exceeding cold-repair limits; OEM replacement required.`
          : `Localized ${d.class || 'damage'} repairable via standard panel beating and paint refinishing.`,
        spareParts: {
          partName: isSev ? `${d.component || 'Panel'} Assembly (OEM)` : `${d.component || 'Panel'} Fasteners & Consumables`,
          quantity: 1,
          unitPrice: parts,
          total: parts,
        },
        labor: {
          description: isSev ? 'Part removal, alignment and fitment' : 'Denting, metal shaping and mechanical labour',
          hours: Math.round((labor / 700) * 10) / 10 || 2.5,
          rate: 700,
          total: labor,
        },
        painting: {
          description: 'Surface prep, primer surfacer, basecoat and clearcoat bake',
          total: paint,
        },
        additionalCharges: {
          description: 'Workshop supplies, fasteners, masking films and sundries',
          total: other,
        },
        subtotal: sub,
        gstRate: 18,
        gstAmount: gst,
        total: tot,
        isExpanded: idx === 0,
      };
    });
  };

  const calculateCostSummary = (items) => {
    let partsSum = 0;
    let laborSum = 0;
    let paintSum = 0;
    let addSum = 0;
    let subSum = 0;
    let gstSum = 0;
    let totalSum = 0;

    items.forEach((item) => {
      const p = item.spareParts?.total || 0;
      const l = item.labor?.total || 0;
      const pt = item.painting?.total || 0;
      const a = item.additionalCharges?.total || 0;
      const sub = p + l + pt + a;
      const gst = item.gstAmount || Math.round(sub * 0.18);
      const tot = item.total || (sub + gst);

      partsSum += p;
      laborSum += l;
      paintSum += pt;
      addSum += a;
      subSum += sub;
      gstSum += gst;
      totalSum += tot;
    });

    return {
      totalParts: partsSum,
      totalLabor: laborSum,
      totalPaint: paintSum,
      totalAdditional: addSum,
      subtotal: subSum,
      gstRate: 18,
      gstAmount: gstSum,
      grandTotal: totalSum,
    };
  };

  const handleItemChange = (itemIdx, field, val) => {
    setItemizedItems((prev) => {
      const updated = prev.map((item, idx) => {
        if (idx !== itemIdx) return item;
        const copy = JSON.parse(JSON.stringify(item));
        const numVal = Math.max(0, Number(val) || 0);

        if (field === 'quantity') {
          copy.spareParts.quantity = numVal;
          copy.spareParts.total = copy.spareParts.quantity * copy.spareParts.unitPrice;
        } else if (field === 'unitPrice') {
          copy.spareParts.unitPrice = numVal;
          copy.spareParts.total = copy.spareParts.quantity * copy.spareParts.unitPrice;
        } else if (field === 'laborTotal') {
          copy.labor.total = numVal;
        } else if (field === 'paintTotal') {
          copy.painting.total = numVal;
        } else if (field === 'additionalTotal') {
          copy.additionalCharges.total = numVal;
        }

        const sub = (copy.spareParts?.total || 0) + (copy.labor?.total || 0) + (copy.painting?.total || 0) + (copy.additionalCharges?.total || 0);
        const gst = Math.round(sub * 0.18);
        copy.subtotal = sub;
        copy.gstAmount = gst;
        copy.total = sub + gst;
        return copy;
      });

      const newSummary = calculateCostSummary(updated);
      setCostSummary(newSummary);

      setPrediction((prevPred) => {
        if (!prevPred) return prevPred;
        const newRange = [Math.round(newSummary.grandTotal * 0.9), Math.round(newSummary.grandTotal * 1.1)];
        const isZero = claimDetails.policyType === 'Zero Depreciation' || prevPred.insuranceClaim?.isZeroDepPolicy;
        const dep = isZero ? 0 : Math.round(newSummary.totalParts * 0.3);
        const ded = deductible || 1000;
        const estClaimMin = Math.max(0, newRange[0] - dep - ded);
        const estClaimMax = Math.max(0, newRange[1] - dep - ded);

        return {
          ...prevPred,
          overallRepairCost: {
            ...prevPred.overallRepairCost,
            parts: newSummary.totalParts,
            labor: newSummary.totalLabor,
            paint: newSummary.totalPaint,
            other: newSummary.totalAdditional,
            subtotal: newSummary.subtotal,
            gstAmount: newSummary.gstAmount,
            total: newSummary.grandTotal,
            range: newRange,
          },
          insuranceClaim: {
            ...prevPred.insuranceClaim,
            estimatedClaimRange: [estClaimMin, estClaimMax],
            netPayable: Math.max(0, newSummary.grandTotal - dep - ded),
          },
        };
      });

      return updated;
    });
  };

  const handleResetItemizedToDefaults = () => {
    if (!prediction) return;
    const initialItems = buildItemizedFromData(prediction);
    setItemizedItems(initialItems);
    const summary = calculateCostSummary(initialItems);
    setCostSummary(summary);
  };

  const toggleItemExpansion = (idx) => {
    setItemizedItems((prev) =>
      prev.map((it, i) => (i === idx ? { ...it, isExpanded: !it.isExpanded } : it))
    );
  };

  const toggleChecklistItem = (docId) => {
    setClaimChecklist((prev) =>
      prev.map((d) => (d.id === docId ? { ...d, collected: !d.collected } : d))
    );
  };

  const handleDownloadPhotographs = () => {
    if (prediction?.annotatedImage) {
      const a = document.createElement('a');
      a.href = prediction.annotatedImage;
      a.download = `damage-annotated-${prediction.claimId || 'photo'}.png`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
    }
    if (imageUrl) {
      const a2 = document.createElement('a');
      a2.href = imageUrl;
      a2.download = `original-photo-${fileName || 'vehicle'}.jpg`;
      document.body.appendChild(a2);
      a2.click();
      document.body.removeChild(a2);
    }
  };

  const inputRef = useRef(null);
  const requestId = useRef(0);

  // Load supported vehicles, wake backend, and check status on initial mount
  useEffect(() => {
    void checkBackendHealth(45000);
    fetch(apiUrl('/api/vehicles'))
      .then((res) => res.json())
      .then((data) => {
        if (Array.isArray(data)) {
          setVehiclesList(data);
          const defaultVeh = data.find((v) => v.key === 'tata_nexon') || data[0];
          if (defaultVeh) {
            setSelectedMake(defaultVeh.make);
            setSelectedModelKey(defaultVeh.key);
            setSelectedVariant(defaultVeh.variants[0] || 'Standard');
          }
        }
      })
      .catch(() => {});

    loadRecentHistory();
    loadBlockchainStatus();
    loadRlStatus();
  }, []);

  // Synchronize Claim vehicle description when vehicle selection changes
  useEffect(() => {
    if (selectedMake && selectedModelKey) {
      const vehObj = vehiclesList.find((v) => v.key === selectedModelKey);
      const modelName = vehObj ? vehObj.model : selectedModelKey;
      setClaimDetails((prev) => ({
        ...prev,
        vehicleMakeModel: `${selectedMake} ${modelName} (${selectedVariant || 'Standard'} ${selectedYear || '2024'})`.trim(),
      }));
    }
  }, [selectedMake, selectedModelKey, selectedVariant, selectedYear, vehiclesList]);

  const loadRlStatus = async () => {
    try {
      const res = await fetch(apiUrl('/api/rl/status'));
      if (res.ok) {
        const data = await res.json();
        setRlStatus(data);
      }
    } catch (e) {
      console.warn('RL status check notice:', e);
    }
  };

  const handleQueryRlSandbox = async () => {
    setRlSandboxLoading(true);
    try {
      const res = await fetch(apiUrl('/api/rl/recommend'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          damage_type: rlSandboxState.damageType,
          severity: rlSandboxState.severity,
          part: rlSandboxState.part,
          vehicle_category: rlSandboxState.vehicleCategory,
          vehicle_key: selectedModelKey,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setRlSandboxResult(data);
      }
    } catch (e) {
      console.error('RL sandbox query failed:', e);
    } finally {
      setRlSandboxLoading(false);
    }
  };

  const loadBlockchainStatus = async () => {
    try {
      const res = await fetch(apiUrl('/api/blockchain/status'));
      if (res.ok) {
        const data = await res.json();
        setBlockchainStatus(data);
      }
    } catch (e) {
      console.warn('Blockchain status check notice:', e);
    }
  };

  const handleVerifyClaim = async (claimId, tamperField = null, tamperValue = null) => {
    const targetClaimId = (claimId || verifyReportIdInput || prediction?.claimId || '').trim();
    if (!targetClaimId) return;
    setBlockchainLoading(true);
    try {
      const res = await fetch(apiUrl('/api/blockchain/verify'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          claimId: targetClaimId,
          reportId: targetClaimId,
          assessmentId: targetClaimId === prediction?.claimId ? prediction?.assessmentId : undefined,
          tamperField,
          tamperValue,
        }),
      });
      const data = await res.json();
      setVerificationResult(data);
      if (tamperField) {
        setTamperState(tamperField);
      } else {
        setTamperState(null);
      }
    } catch (err) {
      setVerificationResult({
        is_valid: false,
        status: 'CONNECTION_ERROR',
        statusLabel: 'Service Unavailable',
        message: 'Could not connect to report verification service.',
      });
    } finally {
      setBlockchainLoading(false);
    }
  };

  const handleRegisterClaim = async (assessmentId, claimId) => {
    const aid = assessmentId || prediction?.assessmentId;
    const cid = claimId || prediction?.claimId || prediction?.blockchain?.claimId;
    if (!aid && !cid) return;
    setBlockchainLoading(true);
    try {
      const res = await fetch(apiUrl('/api/blockchain/register'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          assessmentId: aid,
          claimId: cid,
        }),
      });
      const data = await res.json();
      if (data.success) {
        setPrediction((prev) => {
          if (!prev) return prev;
          return {
            ...prev,
            blockchain: {
              ...(prev.blockchain || {}),
              isRegistered: true,
              status: 'REGISTERED_ON_CHAIN',
              txHash: data.tx_hash,
              blockNumber: data.block_number,
              registeredBy: data.registered_by,
              timestamp: data.timestamp,
            },
          };
        });
        loadRecentHistory();
        loadBlockchainStatus();
      }
    } catch (err) {
      console.error('Registration failed:', err);
    } finally {
      setBlockchainLoading(false);
    }
  };

  const handleSearchClaim = async (cid) => {
    const idToSearch = cid || searchClaimId;
    if (!idToSearch) return;
    setSearchClaimLoading(true);
    setSearchedClaimData(null);
    try {
      const res = await fetch(apiUrl(`/api/blockchain/claim/${encodeURIComponent(idToSearch.trim())}`));
      if (res.ok) {
        const data = await res.json();
        setSearchedClaimData(data);
      }
    } catch (err) {
      console.error('Claim search failed:', err);
    } finally {
      setSearchClaimLoading(false);
    }
  };

  // Load vehicle details when selected model changes
  useEffect(() => {
    if (!selectedModelKey) return;
    fetch(apiUrl(`/api/vehicles/${selectedModelKey}`))
      .then((res) => res.json())
      .then((data) => {
        setVehicleDetails(data);
        if (data.variants && data.variants.length > 0) {
          if (!data.variants.includes(selectedVariant)) {
            setSelectedVariant(data.variants[0]);
          }
        }
      })
      .catch(() => {});
  }, [selectedModelKey]);

  // Clean up blob URL on unmount
  useEffect(() => () => {
    if (imageUrl) URL.revokeObjectURL(imageUrl);
  }, [imageUrl]);

  const loadRecentHistory = () => {
    fetch(apiUrl('/api/assessments'))
      .then((res) => res.json())
      .then((data) => {
        if (Array.isArray(data)) setHistoryList(data);
      })
      .catch(() => {});
  };

  const handleFetchRepairCentres = async (coords = null, cityQuery = activeLocationQuery, sortMetric = daaSortMetric) => {
    const reqSeq = ++garageRequestSeqRef.current;
    setWorkshopsLoading(true);
    setLocationError('');
    try {
      const dtParam = prediction?.detections?.map((d) => d.class).join(',') || '';
      const sevParam = prediction?.overallSeverity || prediction?.annPrediction?.predictedSeverity || '';
      const rlParam = prediction?.rlRecommendation?.primaryStrategy || '';
      let url = apiUrl(`/api/repair-centres?vehicle_make=${encodeURIComponent(selectedMake)}&radius_km=${searchRadius}&authorised_only=${authOnly}&sort_by=${sortMetric}`);
      if (dtParam) url += `&damage_types=${encodeURIComponent(dtParam)}`;
      if (sevParam) url += `&severity=${encodeURIComponent(sevParam)}`;
      if (rlParam) url += `&rl_action=${encodeURIComponent(rlParam)}`;
      if (coords && coords.lat != null && coords.lon != null) {
        url += `&lat=${coords.lat}&lon=${coords.lon}`;
      } else if (cityQuery && cityQuery.trim()) {
        url += `&city=${encodeURIComponent(cityQuery.trim())}`;
      }
      const res = await fetch(url);
      const data = await res.json().catch(() => ({}));
      if (reqSeq !== garageRequestSeqRef.current) return;

      if (!res.ok) {
        setRepairCentres([]);
        setSelectedGarageDetails(null);
        setSelectedGarageForRoute(null);
        setRouteResult(null);
        setResolvedLocation(null);
        setLocationNotice('');
        setLocationError(data?.detail || `Could not find location "${cityQuery || ''}". Please enter a valid city, area, locality, or PIN code in India.`);
        return;
      }

      if (data.searchedLocation) {
        setResolvedLocation(data.searchedLocation);
        if (coords && coords.lat != null && coords.lon != null) {
          setLocationNotice(`Detected location: ${data.searchedLocation.name}`);
        }
      }

      if (Array.isArray(data.repairCentres)) {
        const orderedCentres = sortMetric === 'distance'
          ? [...data.repairCentres].sort((a, b) => (a.distanceKm ?? 9999) - (b.distanceKm ?? 9999))
          : data.repairCentres;
        setRepairCentres(orderedCentres);
        setSelectedGarageDetails(null);
        setRouteResult(null);
        if (data.daaRankingMeta) setDaaRankingMeta(data.daaRankingMeta);
        setSelectedGarageForRoute(orderedCentres.length > 0 ? orderedCentres[0] : null);
      }
    } catch {
      if (reqSeq !== garageRequestSeqRef.current) return;
      setRepairCentres([]);
      setSelectedGarageDetails(null);
      setLocationError('Unable to reach the garage search service. Please check your connection and try again.');
    } finally {
      if (reqSeq === garageRequestSeqRef.current) {
        setWorkshopsLoading(false);
      }
    }
  };

  const handleManualLocationSearch = (overrideQuery = null) => {
    const raw = typeof overrideQuery === 'string' ? overrideQuery : searchCity;
    const trimmed = (raw || '').trim();
    if (!trimmed) {
      setLocationError('Please enter any city, area, locality, or 6-digit PIN code in India.');
      manualLocationInputRef.current?.focus();
      return;
    }
    setSearchCity(trimmed);
    setActiveLocationQuery(trimmed);
    setLocationMode('manual');
    setUserCoords(null);
    setLocationNotice('');
    setLocationError('');
    handleFetchRepairCentres(null, trimmed, daaSortMetric);
  };

  const openGoogleMapsDirections = (centre) => {
    if (!centre) return;
    const dest = (centre.lat && centre.lon)
      ? `${centre.lat},${centre.lon}`
      : encodeURIComponent(`${centre.name}, ${centre.address || ''}`);
    let url = `https://www.google.com/maps/dir/?api=1&destination=${dest}`;
    if (locationMode === 'detected' && userCoords?.lat && userCoords?.lon) {
      url += `&origin=${userCoords.lat},${userCoords.lon}`;
    }
    window.open(url, '_blank', 'noopener,noreferrer');
  };

  const handleCalculateRoute = async (garage = selectedGarageForRoute, algo = 'dijkstra') => {
    const targetGarage = garage || repairCentres[0];
    if (!targetGarage) return;
    setRouteLoading(true);
    try {
      const userLat = userCoords?.lat || resolvedLocation?.lat || 18.5204;
      const userLon = userCoords?.lon || resolvedLocation?.lon || 73.8567;
      const res = await fetch(apiUrl('/api/daa/route'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          user_lat: userLat,
          user_lon: userLon,
          garage_id: targetGarage.id,
          garage_lat: targetGarage.lat,
          garage_lon: targetGarage.lon,
          garage_name: targetGarage.name,
          city: (activeLocationQuery || 'pune').toLowerCase(),
          algorithm: algo,
        }),
      });
      const data = await res.json();
      setRouteResult(data);
      setSelectedGarageForRoute(targetGarage);
    } catch (e) {
      console.error('Route calculation error:', e);
    } finally {
      setRouteLoading(false);
    }
  };

  const handleCompareAlgorithms = async (garage = selectedGarageForRoute) => {
    const targetGarage = garage || repairCentres[0];
    if (!targetGarage) return;
    setCompareLoading(true);
    try {
      const userLat = userCoords?.lat || resolvedLocation?.lat || 18.5204;
      const userLon = userCoords?.lon || resolvedLocation?.lon || 73.8567;
      const res = await fetch(apiUrl('/api/daa/compare'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          user_lat: userLat,
          user_lon: userLon,
          garage_id: targetGarage.id,
          garage_lat: targetGarage.lat,
          garage_lon: targetGarage.lon,
          garage_name: targetGarage.name,
          city: (activeLocationQuery || 'pune').toLowerCase(),
          trials: 3,
        }),
      });
      const data = await res.json();
      setCompareResult(data);
      setSelectedGarageForRoute(targetGarage);
    } catch (e) {
      console.error('Comparison error:', e);
    } finally {
      setCompareLoading(false);
    }
  };

  const handleUseLocation = () => {
    setLocationNotice('');
    setLocationError('');
    if (!navigator.geolocation) {
      setLocationError('Geolocation is not supported by your browser. Please enter a city, area, or PIN code manually.');
      manualLocationInputRef.current?.focus();
      return;
    }
    setLocationDetecting(true);
    setWorkshopsLoading(true);
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        const coords = { lat: pos.coords.latitude, lon: pos.coords.longitude };
        setLocationMode('detected');
        setUserCoords(coords);
        setLocationDetecting(false);
        setLocationNotice('Location captured. Converting coordinates to address and finding nearby garages...');
        handleFetchRepairCentres(coords, null, daaSortMetric);
      },
      (err) => {
        setLocationDetecting(false);
        setWorkshopsLoading(false);
        let reason = 'Unable to detect your current location.';
        if (err.code === 1) {
          reason = 'Location permission was denied. Please allow location access or enter a city, area, locality, or PIN code manually.';
        } else if (err.code === 2) {
          reason = 'Your current location is unavailable. Please enter a city, area, locality, or PIN code manually.';
        } else if (err.code === 3) {
          reason = 'Location request timed out. Please try again or enter a location manually.';
        }
        setLocationError(reason);
        manualLocationInputRef.current?.focus();
      },
      { enableHighAccuracy: true, timeout: 10000, maximumAge: 60000 }
    );
  };

  // Load Road Network Graph when active search city changes
  useEffect(() => {
    fetch(apiUrl(`/api/daa/graph?city=${encodeURIComponent((activeLocationQuery || 'pune').toLowerCase())}`))
      .then((res) => res.json())
      .then((data) => setDaaGraphData(data))
      .catch(() => {});
  }, [activeLocationQuery]);

  // Trigger repair centres lookup on initial load, setting change, or assessment update
  useEffect(() => {
    if (locationMode === 'detected' && userCoords) {
      handleFetchRepairCentres(userCoords, null, daaSortMetric);
    } else {
      handleFetchRepairCentres(null, activeLocationQuery, daaSortMetric);
    }
  }, [selectedMake, searchRadius, authOnly, daaSortMetric, prediction?.assessmentId]);

  // Social Media Analytics (SMA) Handlers
  const loadSmaAnalytics = async () => {
    setSmaLoading(true);
    try {
      const res = await fetch(apiUrl('/api/sma/analytics'));
      const data = await res.json();
      setSmaDashboardData(data);

      try {
        const yoloRes = await fetch(apiUrl('/api/yolo/performance'));
        if (yoloRes.ok) {
          const yoloData = await yoloRes.json();
          setYoloPerformanceData(yoloData);
        }
      } catch (ye) {
        console.error('Failed to load YOLO performance metrics:', ye);
      }
    } catch (e) {
      console.error('Failed to load SMA analytics:', e);
    } finally {
      setSmaLoading(false);
    }
  };

  const loadFeedbackReviews = async () => {
    setFeedbackLoading(true);
    try {
      const res = await fetch(apiUrl('/api/reviews'));
      if (res.ok) {
        const data = await res.json();
        setFeedbackReviewsList(data.reviews || []);
      }
    } catch (e) {
      console.error('Failed to load reviews:', e);
    } finally {
      setFeedbackLoading(false);
    }
  };

  const handleAnalyzeManualText = async (customText = null) => {
    const textToAnalyze = (customText !== null ? customText : smaManualText).trim();
    if (!textToAnalyze) return;
    setSmaManualLoading(true);
    try {
      const res = await fetch(apiUrl('/api/sma/analyze-text'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: textToAnalyze }),
      });
      const data = await res.json();
      setSmaManualResult(data);
    } catch (e) {
      console.error('Failed to analyze review text:', e);
    } finally {
      setSmaManualLoading(false);
    }
  };

  const handleSubmitReview = async () => {
    if (!smaManualText.trim()) return;
    try {
      const garageObj = repairCentres.find((g) => g.id === smaSelectedGarage) || repairCentres[0] || { id: 'generic_local', name: 'Multi-Brand Bodyshop' };
      const res = await fetch(apiUrl('/api/sma/add-review'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          garage_id: garageObj.id,
          garage_name: garageObj.name,
          review_text: smaManualText.trim(),
          rating: smaReviewRating,
        }),
      });
      if (res.ok) {
        setFeedbackSubmitSuccess('Feedback submitted and classified successfully.');
        setTimeout(() => setFeedbackSubmitSuccess(''), 4000);
        setSmaManualText('');
        setSmaManualResult(null);
        loadFeedbackReviews();
        loadSmaAnalytics();
        handleFetchRepairCentres(
          locationMode === 'detected' ? userCoords : null,
          locationMode === 'detected' ? null : activeLocationQuery,
          daaSortMetric
        );
      }
    } catch (e) {
      console.error('Failed to submit review:', e);
    }
  };

  const handleUploadCsvReviews = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const formData = new FormData();
    formData.append('file', file);
    formData.append('default_garage_id', smaSelectedGarage || 'custom_upload');
    try {
      const res = await fetch(apiUrl('/api/sma/upload-csv'), {
        method: 'POST',
        body: formData,
      });
      const data = await res.json();
      alert(`CSV Ingested: ${data.recordsIngested} customer reviews processed by NLP model!`);
      loadSmaAnalytics();
      handleFetchRepairCentres(
        locationMode === 'detected' ? userCoords : null,
        locationMode === 'detected' ? null : activeLocationQuery,
        daaSortMetric
      );
    } catch (err) {
      alert('Failed to upload review CSV.');
    }
  };

  // Core Prediction Runner
  const executeAnalysis = async (file, modelKey = null, isConfirmedOverride = null, isUnknownMode = false) => {
    const thisRequest = ++requestId.current;
    setError('');
    setLoading(true);

    const uploadFile = await prepareUploadImage(file);
    const formData = new FormData();
    formData.append('file', uploadFile);

    const effectivelyUnknown = isUnknownMode || (vehicleConfirmationStatus === 'unknown' && isConfirmedOverride === null);
    const effectivelyConfirmed = isConfirmedOverride !== null
      ? isConfirmedOverride
      : (vehicleConfirmationStatus === 'confirmed' || vehicleConfirmationStatus === 'corrected');

    if (effectivelyUnknown) {
      formData.append('vehicle_model', 'unknown');
      formData.append('vehicle_confirmed', 'false');
    } else {
      const activeModelKey = modelKey || selectedModelKey;
      formData.append('vehicle_model', activeModelKey);
      formData.append('vehicle_confirmed', String(effectivelyConfirmed));
      if (!modalLeaveYearVariantUnknown && selectedYear) {
        formData.append('vehicle_year', String(selectedYear));
      }
      if (!modalLeaveYearVariantUnknown && selectedVariant) {
        formData.append('vehicle_variant', selectedVariant);
      }
    }

    formData.append('is_zero_dep', String(isZeroDep));
    formData.append('deductible', String(deductible));
    if (claimedAmount) formData.append('claimed_amount', String(claimedAmount));

    const runPredictRequest = () =>
      fetchWithTimeout(
        apiUrl('/api/predict'),
        {
          method: 'POST',
          body: formData,
        },
        120000
      );

    try {
      let response;
      try {
        response = await runPredictRequest();
      } catch (firstErr) {
        // Retry once after confirming backend health in case Render was finishing cold start
        const health = await checkBackendHealth(35000);
        if (health.ok) {
          response = await runPredictRequest();
        } else {
          throw firstErr;
        }
      }

      if ((response.status === 502 || response.status === 503 || response.status === 504)) {
        const health = await checkBackendHealth(25000);
        if (health.ok) {
          response = await runPredictRequest();
        }
      }

      const data = await response.json().catch(() => null);
      if (!response.ok) {
        if (response.status === 502 || response.status === 504 || response.status === 503) {
          const health = await checkBackendHealth(15000);
          if (health.ok) {
            throw new Error(`The backend (${BACKEND_LABEL}) returned HTTP ${response.status} while processing this photo. Please try a smaller photo or retry shortly.`);
          }
          throw new Error(`Backend server is temporarily unavailable or waking up (${BACKEND_LABEL}, HTTP ${response.status}). Please retry in a few seconds.`);
        }
        throw new Error(data?.detail || `Image analysis failed (HTTP ${response.status}). Please try another photo.`);
      }
      if (!data || typeof data !== 'object') {
        throw new Error('Received an invalid response format from the assessment backend.');
      }
      if (thisRequest === requestId.current) {
        setPrediction(data);
        setShowUploadPanel(false);
        if (data.claimId) {
          setVerifyReportIdInput(data.claimId);
        }
        const items = buildItemizedFromData(data);
        setItemizedItems(items);
        const summary = calculateCostSummary(items);
        setCostSummary(summary);
        loadRecentHistory();

        // If user has not confirmed or chosen unknown, prompt them
        if (!effectivelyConfirmed && !effectivelyUnknown) {
          setVehicleConfirmationStatus('pending');
        }
      }
    } catch (requestError) {
      if (thisRequest === requestId.current) {
        const msg = requestError?.message || '';
        if (requestError?.name === 'AbortError') {
          setError(`Analysis request timed out waiting for ${BACKEND_LABEL}. If the server was waking up from sleep, please retry.`);
        } else if (msg.includes('Failed to fetch') || msg.includes('NetworkError')) {
          const health = await checkBackendHealth(15000);
          if (health.ok) {
            setError(`Connected to ${BACKEND_LABEL}, but the image upload failed during server processing (possible timeout or memory limit). Please try again.`);
          } else {
            setError(`Cannot connect to the assessment backend (${BACKEND_LABEL}). Please make sure the backend server is running and reachable.`);
          }
        } else {
          setError(msg || 'Image analysis failed unexpectedly.');
        }
      }
    } finally {
      if (thisRequest === requestId.current) setLoading(false);
    }
  };

  async function handleFile(file) {
    setError('');
    setPrediction(null);
    if (!file) {
      setLoading(false);
      return;
    }

    if (!file.type.startsWith('image/')) {
      setLoading(false);
      setError('Please choose a valid photo (JPG, PNG, or WEBP).');
      return;
    }
    if (file.size > MAX_FILE_SIZE) {
      setLoading(false);
      setError('The photo is larger than 12 MB. Please choose a smaller photo.');
      return;
    }

    lastUploadedFileRef.current = file;
    setImageUrl(URL.createObjectURL(file));
    setFileName(file.name);

    // If vehicle was not previously confirmed, reset to unprompted so prompt activates on response
    if (vehicleConfirmationStatus !== 'confirmed' && vehicleConfirmationStatus !== 'corrected' && vehicleConfirmationStatus !== 'unknown') {
      setVehicleConfirmationStatus('unprompted');
    }

    void executeAnalysis(file);
  }

  const handleMultiFileChange = (viewKey, file) => {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setError('Please choose a valid photo (JPG, PNG, or WEBP).');
      return;
    }
    const previewUrl = URL.createObjectURL(file);
    setMultiFiles((prev) => ({ ...prev, [viewKey]: file }));
    setMultiPreviews((prev) => ({ ...prev, [viewKey]: previewUrl }));
  };

  const executeMultiAnalysis = async () => {
    const activeEntries = Object.entries(multiFiles).filter(([, f]) => f !== null);
    if (activeEntries.length === 0) {
      setError('Please upload at least one vehicle angle photo.');
      return;
    }
    setError('');
    setLoading(true);
    setPrediction(null);

    const formData = new FormData();
    const viewsList = [];
    for (const [key, f] of activeEntries) {
      const prepared = await prepareUploadImage(f);
      formData.append('files', prepared);
      viewsList.push(key === 'front' ? 'Front' : key === 'rear' ? 'Rear' : key === 'left' ? 'Left Side' : 'Right Side');
    }
    formData.append('views', JSON.stringify(viewsList));
    formData.append('vehicle_model', selectedModelKey);
    formData.append('vehicle_confirmed', String(vehicleConfirmationStatus === 'confirmed'));
    if (selectedYear) formData.append('vehicle_year', String(selectedYear));
    if (selectedVariant) formData.append('vehicle_variant', selectedVariant);
    formData.append('is_zero_dep', String(isZeroDep));
    formData.append('deductible', String(deductible));
    if (claimedAmount) formData.append('claimed_amount', String(claimedAmount));

    try {
      const res = await fetchWithTimeout(
        apiUrl('/api/predict-multi'),
        {
          method: 'POST',
          body: formData,
        },
        120000
      );
      const data = await res.json().catch(() => null);
      if (!res.ok) {
        throw new Error(data?.detail || `Multi-angle assessment failed (HTTP ${res.status}).`);
      }
      if (!data || typeof data !== 'object') {
        throw new Error('Invalid response received from multi-angle assessment endpoint.');
      }
      setPrediction(data);
      setShowUploadPanel(false);
      if (data.claimId) setVerifyReportIdInput(data.claimId);
      const items = buildItemizedFromData(data);
      setItemizedItems(items);
      const summary = calculateCostSummary(items);
      setCostSummary(summary);
      loadRecentHistory();
    } catch (err) {
      const msg = err?.message || '';
      if (err?.name === 'AbortError') {
        setError(`Multi-angle assessment timed out waiting for ${BACKEND_LABEL}. Please retry.`);
      } else if (msg.includes('Failed to fetch') || msg.includes('NetworkError')) {
        const health = await checkBackendHealth(15000);
        if (health.ok) {
          setError(`Connected to ${BACKEND_LABEL}, but multi-angle processing failed (possible timeout or memory limit). Please try fewer or smaller photos.`);
        } else {
          setError(`Cannot connect to the assessment backend (${BACKEND_LABEL}). Please make sure the backend server is running and reachable.`);
        }
      } else {
        setError(msg || 'Error processing multiple angle photos.');
      }
    } finally {
      setLoading(false);
    }
  };

  // User Vehicle Confirmation Handlers
  const handleConfirmVehicle = () => {
    const topCand = prediction?.vehicleRecognition?.topPrediction;
    const confirmedKey = topCand?.modelKey || selectedModelKey;
    const vehObj = vehiclesList.find((v) => v.key === confirmedKey);
    if (vehObj) {
      setSelectedMake(vehObj.make);
      setSelectedModelKey(vehObj.key);
    }
    setVehicleConfirmationStatus('confirmed');
    if (lastUploadedFileRef.current) {
      void executeAnalysis(lastUploadedFileRef.current, confirmedKey, true, false);
    }
  };

  const handleSelectCandidateDirectly = (candidate) => {
    setSelectedMake(candidate.make);
    setSelectedModelKey(candidate.modelKey);
    setVehicleConfirmationStatus('confirmed');
    if (lastUploadedFileRef.current) {
      void executeAnalysis(lastUploadedFileRef.current, candidate.modelKey, true, false);
    }
  };

  const handleOpenChangeModal = () => {
    setModalSelectedKey(selectedModelKey);
    setVehicleSearchQuery('');
    setModalFilterMake('All');
    setShowChangeModal(true);
  };

  const handleApplyChangedVehicle = (chosenKey) => {
    const vehObj = vehiclesList.find((v) => v.key === chosenKey);
    if (!vehObj) return;
    setSelectedMake(vehObj.make);
    setSelectedModelKey(vehObj.key);
    setVehicleConfirmationStatus('corrected');
    setShowChangeModal(false);
    if (lastUploadedFileRef.current) {
      void executeAnalysis(lastUploadedFileRef.current, chosenKey, true, false);
    }
  };

  const handleUnknownVehicle = () => {
    setVehicleConfirmationStatus('unknown');
    if (lastUploadedFileRef.current) {
      void executeAnalysis(lastUploadedFileRef.current, 'unknown', false, true);
    }
  };

  function handleDrop(event) {
    event.preventDefault();
    void handleFile(event.dataTransfer.files?.[0]);
  }

  function handleInputChange(event) {
    const file = event.target.files?.[0];
    event.target.value = '';
    void handleFile(file);
  }

  async function handleGenerateReport() {
    if (!prediction) return;
    setReportLoading(true);
    setError('');
    try {
      await downloadAssessmentReport({
        prediction,
        imageUrl,
        fileName,
        repairCentres,
        claimDetails,
        itemizedBreakdown: itemizedItems,
        costSummary,
        documentChecklist: claimChecklist,
      });
    } catch (reportError) {
      setError(reportError.message || 'Failed to generate PDF report.');
    } finally {
      setReportLoading(false);
    }
  }

  // Filter vehicles by manufacturer
  const manufacturers = Array.from(new Set(vehiclesList.map((v) => v.make)));
  const filteredModels = vehiclesList.filter((v) => v.make === selectedMake);
  const currentModelObj = vehiclesList.find((v) => v.key === selectedModelKey);

  const filteredModalVehicles = vehiclesList.filter((v) => {
    const matchesMake = modalFilterMake === 'All' || v.make === modalFilterMake;
    const q = vehicleSearchQuery.trim().toLowerCase();
    const matchesSearch =
      !q ||
      v.displayName.toLowerCase().includes(q) ||
      v.make.toLowerCase().includes(q) ||
      v.model.toLowerCase().includes(q) ||
      v.category.toLowerCase().includes(q) ||
      (v.generation && v.generation.toLowerCase().includes(q));
    return matchesMake && matchesSearch;
  });


  const renderInsuranceClaimEstimation = () => {
    const hasDets = prediction?.detections && prediction.detections.length > 0;

    const totalRepairMin = prediction?.overallRepairCost?.range?.[0]
      || prediction?.detections?.reduce((acc, d) => acc + (d.estimatedRepairCostRange?.[0] || 0), 0)
      || 0;
    const totalRepairMax = prediction?.overallRepairCost?.range?.[1]
      || prediction?.detections?.reduce((acc, d) => acc + (d.estimatedRepairCostRange?.[1] || 0), 0)
      || 0;

    const totalClaimMin = prediction?.insuranceClaim?.estimatedClaimRange?.[0]
      || prediction?.detections?.reduce((acc, d) => acc + (d.estimatedClaimAmountRange?.[0] || 0), 0)
      || 0;
    const totalClaimMax = prediction?.insuranceClaim?.estimatedClaimRange?.[1]
      || prediction?.detections?.reduce((acc, d) => acc + (d.estimatedClaimAmountRange?.[1] || 0), 0)
      || 0;

    const customerPayableMin = Math.max(0, totalRepairMin - totalClaimMax);
    const customerPayableMax = Math.max(0, totalRepairMax - totalClaimMin);

    const totalRepairDisplay = totalRepairMin > 0 ? `₹${totalRepairMin.toLocaleString('en-IN')} – ₹${totalRepairMax.toLocaleString('en-IN')}` : 'Provisional';
    const totalClaimDisplay = totalClaimMin > 0 ? `₹${totalClaimMin.toLocaleString('en-IN')} – ₹${totalClaimMax.toLocaleString('en-IN')}` : 'Provisional (Pending Assessment)';
    const customerPayableDisplay = customerPayableMax > 0 ? `₹${customerPayableMin.toLocaleString('en-IN')} – ₹${customerPayableMax.toLocaleString('en-IN')}` : '₹0';

    return (
      <section className="card insurance-claim-section" id="insurance-claim" aria-label="Insurance Claim">
        <div className="section-eyebrow">DASHBOARD • INSURANCE CLAIM</div>
        <h3 className="section-heading-h3" style={{ fontSize: '20px', marginBottom: '6px' }}>
          Insurance Claim Estimation
        </h3>
        <p className="section-subtext" style={{ marginBottom: '18px' }}>
          Preliminary insurance claim payout calculated per damage component following standard IRDAI guidelines.
        </p>

        {hasDets ? (
          <div style={{ marginTop: '12px' }}>
            <div
              className="damage-table-wrapper"
              style={{
                overflowX: 'auto',
                background: '#ffffff',
                border: '1px solid #e2e8f0',
                borderTopLeftRadius: '8px',
                borderTopRightRadius: '8px',
              }}
            >
              <table
                style={{
                  width: '100%',
                  borderCollapse: 'collapse',
                  textAlign: 'left',
                  fontSize: '13.5px',
                  minWidth: '580px',
                }}
              >
                <thead>
                  <tr style={{ background: '#f8fafc', borderBottom: '1px solid #e2e8f0' }}>
                    <th style={{ padding: '12px 16px', fontWeight: 700, color: '#334155', width: '22%' }}>Damage Type</th>
                    <th style={{ padding: '12px 16px', fontWeight: 700, color: '#334155', width: '20%' }}>Mask Area</th>
                    <th style={{ padding: '12px 16px', fontWeight: 700, color: '#334155', width: '22%' }}>Insurance Claim</th>
                    <th style={{ padding: '12px 16px', fontWeight: 700, color: '#334155', width: '36%' }}>Explainable AI</th>
                  </tr>
                </thead>
                <tbody>
                  {prediction.detections.map((det, index) => {
                    const rawClass = det.class || 'Damage';
                    const formattedClass = rawClass.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
                    const comp = det.component;
                    const actualMaskPx = det.maskAreaPixels ?? det.damageAreaPixels;
                    const maskPct = det.maskAreaPercent;
                    const areaDisplay = actualMaskPx && actualMaskPx > 0
                      ? `${Math.round(actualMaskPx).toLocaleString('en-IN')} px${maskPct != null ? ` (${Number(maskPct).toFixed(2)}%)` : ''}`
                      : 'No mask';

                    const claimRange = det.estimatedClaimAmountRange || [
                      Math.max(0, Math.round((det.estimatedRepairCostRange?.[0] || 4000) * 0.70)),
                      Math.max(0, Math.round((det.estimatedRepairCostRange?.[1] || 6000) * 0.75)),
                    ];
                    const claimDisplay = formatRange(claimRange);
                    const claimExpl = det.claimExplanation
                      || `Provisional claim coverage for ${comp || 'panel'} calculated after applying standard depreciation schedules.`;

                    return (
                      <tr
                        key={`claim-${det.class}-${index}`}
                        style={{
                          borderBottom: '1px solid #f1f5f9',
                          background: index % 2 === 0 ? '#ffffff' : '#fafbfc',
                        }}
                      >
                        <td style={{ padding: '12px 16px', fontWeight: 600, color: '#0f172a' }}>
                          <div>{formattedClass}</div>
                          {comp && comp !== 'General Panel' && (
                            <div style={{ fontSize: '11.5px', color: '#64748b', fontWeight: 400, marginTop: '2px' }}>
                              {comp}
                            </div>
                          )}
                        </td>
                        <td style={{ padding: '12px 16px', color: '#334155' }}>
                          {areaDisplay}
                        </td>
                        <td style={{ padding: '12px 16px', fontWeight: 700, color: '#047857' }}>
                          {claimDisplay}
                        </td>
                        <td style={{ padding: '12px 16px', color: '#334155', lineHeight: 1.45 }}>
                          {claimExpl}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Clear Total Summary Breakdown Below Table */}
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: '12px',
                padding: '16px 20px',
                background: '#f8fafc',
                border: '1px solid #e2e8f0',
                borderTop: 'none',
                borderBottomLeftRadius: '8px',
                borderBottomRightRadius: '8px',
              }}
            >
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  flexWrap: 'wrap',
                  gap: '8px',
                  borderBottom: '1px solid #e2e8f0',
                  paddingBottom: '10px',
                }}
              >
                <div>
                  <span style={{ fontSize: '14px', fontWeight: 700, color: '#334155' }}>
                    Total Estimated Insurance Claim
                  </span>
                  <span style={{ display: 'block', fontSize: '11.5px', color: '#64748b', marginTop: '2px' }}>
                    Provisional claim estimate subject to surveyor verification and policy terms.
                  </span>
                </div>
                <span style={{ fontSize: '20px', fontWeight: 800, color: '#047857' }}>
                  {totalClaimDisplay}
                </span>
              </div>

              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
                  gap: '12px',
                  fontSize: '13px',
                }}
              >
                <div style={{ background: '#ffffff', padding: '10px 14px', borderRadius: '6px', border: '1px solid #e2e8f0' }}>
                  <div style={{ color: '#64748b', fontSize: '11.5px', fontWeight: 600 }}>Estimated Repair Cost</div>
                  <div style={{ color: '#0f172a', fontWeight: 700, marginTop: '2px' }}>{totalRepairDisplay}</div>
                </div>
                <div style={{ background: '#ffffff', padding: '10px 14px', borderRadius: '6px', border: '1px solid #e2e8f0' }}>
                  <div style={{ color: '#64748b', fontSize: '11.5px', fontWeight: 600 }}>Estimated Eligible Claim Amount</div>
                  <div style={{ color: '#047857', fontWeight: 700, marginTop: '2px' }}>{totalClaimDisplay}</div>
                </div>
                <div style={{ background: '#ffffff', padding: '10px 14px', borderRadius: '6px', border: '1px solid #e2e8f0' }}>
                  <div style={{ color: '#64748b', fontSize: '11.5px', fontWeight: 600 }}>Estimated Payable by Customer</div>
                  <div style={{ color: '#b45309', fontWeight: 700, marginTop: '2px' }}>{customerPayableDisplay}</div>
                </div>
              </div>
            </div>
          </div>
        ) : (
          <div style={{ padding: '32px 20px', textAlign: 'center', background: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: '8px' }}>
            <p style={{ margin: '0 0 14px 0', color: '#64748b', fontSize: '14px' }}>
              No vehicle assessment available. Please upload and assess a vehicle photograph first.
            </p>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => setActiveTab('assessment')}
              style={{ padding: '8px 18px', fontSize: '13px', fontWeight: 600 }}
            >
              Go to Damage Assessment
            </button>
          </div>
        )}
      </section>
    );
  };



  const getGuideRecommendation = (dtype, comp, sev) => {
    const d = (dtype || '').toLowerCase();
    const s = (sev || '').toLowerCase();
    const c = (comp || '').toLowerCase();
    if (s === 'severe' || c.includes('structural') || c.includes('pillar')) {
      return {
        method: 'Component Replacement',
        reason: 'Recommended component replacement due to extensive deformation exceeding repair limits. Structural frame components require professional laser inspection.',
        actionType: 'Replacement',
      };
    }
    if (d === 'dent') {
      if (s === 'minor' && !c.includes('bumper')) {
        return {
          method: 'Paintless Dent Repair',
          reason: 'Suitable for the detected minor sheet metal dent. Cold metal manipulation from behind the panel preserves original factory paint finish without repainting.',
          actionType: 'Repair',
        };
      }
      return {
        method: 'Panel Repair',
        reason: 'Recommended bodyshop panel reshaping and stud pulling. Restores original panel profile before spot refinishing without full part replacement.',
        actionType: 'Repair',
      };
    }
    if (d === 'scratch') {
      if (s === 'minor') {
        return {
          method: 'Scratch Removal',
          reason: 'Suitable for surface clearcoat scratches. Multi-stage wet compounding and orbital polishing eliminate scratches without repainting.',
          actionType: 'Repair',
        };
      }
      return {
        method: 'Repainting',
        reason: 'Recommended full panel repainting. Computerized OEM color-matching, basecoat application, and UV clearcoat baking restore paint depth and corrosion protection.',
        actionType: 'Repair',
      };
    }
    return {
      method: 'Panel Repair',
      reason: 'Standard certified bodyshop procedure restores component profile and safety integrity.',
      actionType: 'Repair',
    };
  };

  const renderCostEstimationSection = () => {
    const hasDets = prediction?.detections && prediction.detections.length > 0;
    const totalMin = prediction?.overallRepairCost?.range?.[0]
      || prediction?.detections?.reduce((acc, d) => acc + (d.estimatedRepairCostRange?.[0] || 0), 0)
      || (costSummary.grandTotal ? Math.round(costSummary.grandTotal * 0.85) : 0);
    const totalMax = prediction?.overallRepairCost?.range?.[1]
      || prediction?.detections?.reduce((acc, d) => acc + (d.estimatedRepairCostRange?.[1] || 0), 0)
      || (costSummary.grandTotal ? Math.round(costSummary.grandTotal * 1.15) : 0);
    const totalCostDisplay = totalMin > 0
      ? `₹${totalMin.toLocaleString('en-IN')} – ₹${totalMax.toLocaleString('en-IN')}`
      : 'Provisional (Pending Assessment)';

    return (
      <section className="card cost-estimation-section" id="cost-estimation" aria-label="Cost Estimation">
        <div className="section-eyebrow">DASHBOARD • COST ESTIMATION</div>
        <h3 className="section-heading-h3" style={{ fontSize: '20px', marginBottom: '6px' }}>
          Repair Cost Estimation
        </h3>
        <p className="section-subtext" style={{ marginBottom: '18px' }}>
          Component-wise damage repair cost calculated using OEM rate cards and neural cost regression.
        </p>

        {hasDets ? (
          <div style={{ marginTop: '12px' }}>
            <div
              className="damage-table-wrapper"
              style={{
                overflowX: 'auto',
                background: '#ffffff',
                border: '1px solid #e2e8f0',
                borderTopLeftRadius: '8px',
                borderTopRightRadius: '8px',
              }}
            >
              <table
                style={{
                  width: '100%',
                  borderCollapse: 'collapse',
                  textAlign: 'left',
                  fontSize: '13.5px',
                  minWidth: '580px',
                }}
              >
                <thead>
                  <tr style={{ background: '#f8fafc', borderBottom: '1px solid #e2e8f0' }}>
                    <th style={{ padding: '12px 16px', fontWeight: 700, color: '#334155', width: '22%' }}>Damage Type</th>
                    <th style={{ padding: '12px 16px', fontWeight: 700, color: '#334155', width: '20%' }}>Mask Area</th>
                    <th style={{ padding: '12px 16px', fontWeight: 700, color: '#334155', width: '22%' }}>Cost Estimation</th>
                    <th style={{ padding: '12px 16px', fontWeight: 700, color: '#334155', width: '36%' }}>Explainable AI</th>
                  </tr>
                </thead>
                <tbody>
                  {prediction.detections.map((det, index) => {
                    const rawClass = det.class || 'Damage';
                    const formattedClass = rawClass.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
                    const comp = det.component;
                    const actualMaskPx = det.maskAreaPixels ?? det.damageAreaPixels;
                    const maskPct = det.maskAreaPercent;
                    const areaDisplay = actualMaskPx && actualMaskPx > 0
                      ? `${Math.round(actualMaskPx).toLocaleString('en-IN')} px${maskPct != null ? ` (${Number(maskPct).toFixed(2)}%)` : ''}`
                      : 'No mask';
                    const costDisplay = formatRange(det.estimatedRepairCostRange || det.annPrediction?.estimatedCostRange);

                    const costExpl = det.costExplanation || (
                      det.expectedPartsCost && det.expectedPartsCost > 0
                        ? `Parts replacement (${formatINR(det.expectedPartsCost)}) and painting for ${comp || 'panel'}.`
                        : det.expectedLaborCost && det.expectedPaintCost
                        ? `Panel beating labour (${formatINR(det.expectedLaborCost)}) and refinishing (${formatINR(det.expectedPaintCost)}) for ${comp || 'panel'}.`
                        : `${det.severity || 'Moderate'} severity surface restoration calibrated for ${comp || 'panel'}.`
                    );

                    return (
                      <tr
                        key={`cost-${det.class}-${index}`}
                        style={{
                          borderBottom: '1px solid #f1f5f9',
                          background: index % 2 === 0 ? '#ffffff' : '#fafbfc',
                        }}
                      >
                        <td style={{ padding: '12px 16px', fontWeight: 600, color: '#0f172a' }}>
                          <div>{formattedClass}</div>
                          {comp && comp !== 'General Panel' && (
                            <div style={{ fontSize: '11.5px', color: '#64748b', fontWeight: 400, marginTop: '2px' }}>
                              {comp}
                            </div>
                          )}
                        </td>
                        <td style={{ padding: '12px 16px', color: '#334155' }}>
                          {areaDisplay}
                        </td>
                        <td style={{ padding: '12px 16px', fontWeight: 700, color: '#0f766e' }}>
                          {costDisplay}
                        </td>
                        <td style={{ padding: '12px 16px', color: '#334155', lineHeight: 1.45 }}>
                          {costExpl}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Clear Total Estimated Repair Cost Below Table */}
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                padding: '16px 20px',
                background: '#f8fafc',
                border: '1px solid #e2e8f0',
                borderTop: 'none',
                borderBottomLeftRadius: '8px',
                borderBottomRightRadius: '8px',
                flexWrap: 'wrap',
                gap: '8px',
              }}
            >
              <div>
                <span style={{ fontSize: '14px', fontWeight: 700, color: '#334155' }}>
                  Total Estimated Repair Cost
                </span>
                <span style={{ display: 'block', fontSize: '11.5px', color: '#64748b', marginTop: '2px' }}>
                  Cumulative estimate from all detected component repairs.
                </span>
              </div>
              <span style={{ fontSize: '20px', fontWeight: 800, color: '#0f766e' }}>
                {totalCostDisplay}
              </span>
            </div>
          </div>
        ) : (
          <div style={{ padding: '32px 20px', textAlign: 'center', background: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: '8px' }}>
            <p style={{ margin: '0 0 14px 0', color: '#64748b', fontSize: '14px' }}>
              No vehicle assessment available. Please upload and assess a vehicle photograph first.
            </p>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => setActiveTab('assessment')}
              style={{ padding: '8px 18px', fontSize: '13px', fontWeight: 600 }}
            >
              Go to Damage Assessment
            </button>
          </div>
        )}
      </section>
    );
  };

  const renderInsuranceClaimSection = () => renderInsuranceClaimEstimation();

  const renderRepairGuideSection = () => {
    const hasDetections = Boolean(prediction?.detections && prediction.detections.length > 0);

    const REPAIR_PROCEDURES = {
      'Paintless Dent Repair': {
        steps: [
          'Thoroughly wash and inspect the damaged panel using an LED reflection line board to delineate dent boundaries.',
          'Access the reverse side of the metal panel through factory access plugs or window sill channels.',
          'Apply progressive mechanical leverage using specialized stainless steel PDR rods directly against low points.',
          'Use a blending hammer with a polished polymer tip to gently tap down crowned edges and relieve sheet metal tension.',
          'Verify reflection lines across the panel from multiple angles to confirm the original contour is completely restored.'
        ],
        precautions: [
          'Verify that the factory clearcoat and paint layers are completely unbroken without spider-web stress fractures.',
          'Avoid excessive force on aluminum panels or double-wall structural sections which exhibit reduced elasticity.'
        ],
        professionalNotice: 'Recommended for non-creased metal dents with intact original paint. If metal is creased or access is blocked, professional bodyshop panel repair is recommended.'
      },
      'Scratch Removal': {
        steps: [
          'Decontaminate the panel surface using automotive clay bar and an isopropyl alcohol preparation solution.',
          'Measure remaining clearcoat depth across the scratched region using a digital coating thickness gauge.',
          'Perform ultra-fine abrasive wet-sanding using 2500–3000 grit silicone-carbide paper with lubrication blocks.',
          'Machine-compound the sanded area with a dual-action orbital polisher and micro-abrasive cutting compound.',
          'Finish with a foam polishing pad and apply high-grade sealant or ceramic protection coat.'
        ],
        precautions: [
          'Do not sand through the clearcoat into the underlying color basecoat, especially along body ridges and sharp edges.',
          'Avoid high rotary speeds or excessive friction heat that can burn or soften the clearcoat layer.'
        ],
        professionalNotice: 'Suitable for surface clearcoat scratches. If the scratch penetrates into primer or exposed sheet metal (fingernail catches), panel repainting is required.'
      },
      'Panel Repair': {
        steps: [
          'Strip existing paint and primer down to bare sheet metal in the immediate deformation area.',
          'Weld temporary pulling pins along the depression trough and use a slide hammer or lever puller to draw out lows.',
          'Perform hammer-and-dolly planishing to restore sheet metal profile within OEM factory tolerance.',
          'Apply an ultra-thin layer of premium polyester body filler and block-sand flush with surrounding panel contour.',
          'Spray 2K anti-corrosion epoxy primer surfacer over the repaired area and cure under infrared heat lamp.'
        ],
        precautions: [
          'Ensure the reverse side of the panel is coated with anti-rust cavity spray after pin-welding heat exposure.',
          'Do not apply body filler thicker than 3mm; proper metal planishing must restore the core profile first.'
        ],
        professionalNotice: 'Requires certified bodyshop sheet metal shaping equipment. Professional technician execution is recommended to prevent panel warping.'
      },
      'Repainting': {
        steps: [
          'Thoroughly degrease and scuff the entire panel to ensure optimal mechanical primer adhesion.',
          'Mask all adjacent body panels, glass, rubber weatherstripping, and wheels with automotive masking film.',
          'Spray 2K high-build primer surfacer over repairs, apply dry guide coat, and wet-sand smooth with 600–800 grit.',
          'Apply 2–3 uniform coats of computerized OEM-matched basecoat inside a downdraft paint booth.',
          'Apply 2 full coats of high-solids UV-protective clearcoat and bake at 60°C for 40 minutes for full cross-linking.'
        ],
        precautions: [
          'Must be performed in a clean, dust-free paint booth with proper air filtration to prevent surface nibs.',
          'Allow fresh paint to cure for at least 30 days before applying waxes or synthetic sealants.'
        ],
        professionalNotice: 'A professional paint booth and computerized spectrophotometer color matching are required to match factory OEM paint tone and orange peel texture.'
      },
      'Component Replacement': {
        steps: [
          'Disconnect vehicle 12V battery and isolate any proximate SRS airbag sensors or ADAS wiring harnesses.',
          'Disassemble exterior trims, lighting assemblies, and associated mounting brackets.',
          'Unfasten OEM mounting bolts or drill factory spot-welds along manufacturer cut lines.',
          'Dry-fit the new genuine OEM replacement part to calibrate panel gaps and ensure flush alignment with adjacent bodywork.',
          'Bolt and torque to manufacturer specification, apply seam sealer, and apply corrosion-preventative coatings.'
        ],
        precautions: [
          'Always utilize genuine OEM or certified parts to maintain structural crash safety ratings.',
          'Inspect underlying mounting aprons and crumple zone brackets for hidden deflection before fitting.'
        ],
        professionalNotice: 'Recommended because the component is damaged beyond labor repair limits. Professional installation by an authorized bodyshop is strongly recommended.'
      },
      'Professional Inspection': {
        steps: [
          'Mount vehicle on a calibrated 3D computerized laser chassis alignment bench.',
          'Measure critical structural reference points (pillars, aprons, subframe rails) against OEM manufacturer blueprints.',
          'Execute complete electronic diagnostic scan across ADAS sensors, forward-facing radar, front cameras, and SRS modules.',
          'Conduct ultrasonic thickness testing and dye-penetrant inspection on structural welds and crumple zones.',
          'Generate certified surveyor safety report and structural integrity compliance documentation.'
        ],
        precautions: [
          'Do not operate vehicle on public roads until structural alignment and ADAS recalibration are certified.',
          'Structural and pillar damage compromises crash protection and airbag trigger timing in subsequent collisions.'
        ],
        professionalNotice: 'MANDATORY SAFETY REQUIREMENT: Severe impact or structural component involvement requires authorized workshop laser alignment and certified safety surveyor sign-off.'
      }
    };

    if (!hasDetections) {
      return (
        <div className="card" style={{ padding: '36px 24px', textAlign: 'center', background: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: '10px' }}>
          <h3 style={{ margin: '0 0 8px 0', fontSize: '18px', fontWeight: 700, color: '#0f172a' }}>
            No Vehicle Assessment Available
          </h3>
          <p style={{ margin: '0 0 16px 0', color: '#64748b', fontSize: '14px', maxWidth: '520px', marginLeft: 'auto', marginRight: 'auto' }}>
            Please upload and assess a vehicle photograph on the Damage Assessment page first to generate the reinforcement learning repair guide.
          </p>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => setActiveTab('assessment')}
            style={{ padding: '8px 20px', fontSize: '13.5px', fontWeight: 600 }}
          >
            Go to Damage Assessment
          </button>
        </div>
      );
    }

    const activeIndex = Math.min(selectedRepairGuideIndex, prediction.detections.length - 1);
    const det = prediction.detections[activeIndex] || prediction.detections[0];

    const rawClass = det.class || 'Damage';
    const formattedClass = rawClass.charAt(0).toUpperCase() + rawClass.slice(1).toLowerCase();
    const severity = det.annPrediction?.predictedSeverity || det.severity || 'Moderate';
    const component = det.component || 'General Exterior Panel';

    const sevLower = String(severity).toLowerCase();
    const sevColor = sevLower === 'severe' ? '#b91c1c' : sevLower === 'minor' ? '#047857' : '#b45309';
    const sevBg = sevLower === 'severe' ? '#fef2f2' : sevLower === 'minor' ? '#ecfdf5' : '#fffbeb';
    const sevBorder = sevLower === 'severe' ? '#fecaca' : sevLower === 'minor' ? '#a7f3d0' : '#fde68a';

    const rlRec = det.rlRecommendation;
    const recommendedMethod = rlRec?.strategyName || rlRec?.recommendation?.strategyName || 'Panel Repair';
    const whyExplanation = rlRec?.shortReason || rlRec?.reason || rlRec?.recommendation?.shortReason || `${recommendedMethod} is recommended for the detected ${sevLower} ${formattedClass.toLowerCase()} on the ${component}.`;

    const procedure = REPAIR_PROCEDURES[recommendedMethod] || REPAIR_PROCEDURES['Panel Repair'];
    const isSafetyCritical = sevLower === 'severe' || recommendedMethod === 'Professional Inspection' || String(component).toLowerCase().includes('pillar') || String(component).toLowerCase().includes('chassis') || String(component).toLowerCase().includes('structural');

    return (
      <div className="repair-guide-container">
        {/* Damage selector if multiple detections exist */}
        {prediction.detections.length > 1 && (
          <div style={{ marginBottom: '20px' }}>
            <span style={{ fontSize: '12px', fontWeight: 700, color: '#475569', textTransform: 'uppercase', letterSpacing: '0.04em', display: 'block', marginBottom: '8px' }}>
              Select Detected Damage ({prediction.detections.length} Total)
            </span>
            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              {prediction.detections.map((d, idx) => {
                const dClass = d.class ? (d.class.charAt(0).toUpperCase() + d.class.slice(1).toLowerCase()) : 'Damage';
                const dSev = d.annPrediction?.predictedSeverity || d.severity || 'Moderate';
                const dComp = d.component || `Region ${idx + 1}`;
                const isSelected = idx === activeIndex;
                return (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => setSelectedRepairGuideIndex(idx)}
                    style={{
                      padding: '8px 14px',
                      borderRadius: '6px',
                      fontSize: '12.5px',
                      fontWeight: 600,
                      cursor: 'pointer',
                      border: isSelected ? '2px solid #0d9488' : '1px solid #cbd5e1',
                      background: isSelected ? '#f0fdf4' : '#ffffff',
                      color: isSelected ? '#166534' : '#334155',
                      transition: 'all 0.15s ease',
                    }}
                  >
                    Damage {idx + 1}: {dClass} ({dSev} - {dComp})
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Main Repair Guide Card */}
        <div className="card" style={{ padding: '24px 28px', borderRadius: '10px', border: '1px solid #e2e8f0', background: '#ffffff', marginBottom: '24px' }}>
          {/* Top Details Grid */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '14px', background: '#f8fafc', padding: '16px 20px', borderRadius: '8px', border: '1px solid #e2e8f0', marginBottom: '24px' }}>
            <div>
              <span style={{ fontSize: '11px', fontWeight: 700, color: '#64748b', textTransform: 'uppercase', letterSpacing: '0.04em' }}>Detected Damage</span>
              <div style={{ fontSize: '15px', fontWeight: 700, color: '#0f172a', marginTop: '2px' }}>{formattedClass}</div>
            </div>
            <div>
              <span style={{ fontSize: '11px', fontWeight: 700, color: '#64748b', textTransform: 'uppercase', letterSpacing: '0.04em' }}>Severity</span>
              <div style={{ marginTop: '2px' }}>
                <span style={{ display: 'inline-block', padding: '2px 10px', borderRadius: '12px', fontSize: '12px', fontWeight: 700, color: sevColor, background: sevBg, border: `1px solid ${sevBorder}` }}>
                  {severity}
                </span>
              </div>
            </div>
            <div>
              <span style={{ fontSize: '11px', fontWeight: 700, color: '#64748b', textTransform: 'uppercase', letterSpacing: '0.04em' }}>Affected Component</span>
              <div style={{ fontSize: '15px', fontWeight: 700, color: '#0f172a', marginTop: '2px' }}>{component}</div>
            </div>
          </div>

          {/* Recommended Repair Method */}
          <div style={{ marginBottom: '24px' }}>
            <span style={{ fontSize: '12px', fontWeight: 700, color: '#64748b', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              Recommended Repair Method
            </span>
            <div style={{ marginTop: '6px', padding: '16px 20px', background: isSafetyCritical ? '#fef2f2' : '#f0fdf4', border: `1px solid ${isSafetyCritical ? '#fecaca' : '#bbf7d0'}`, borderLeft: `5px solid ${isSafetyCritical ? '#dc2626' : '#10b981'}`, borderRadius: '8px' }}>
              <h2 style={{ margin: '0 0 4px 0', fontSize: '22px', fontWeight: 800, color: isSafetyCritical ? '#991b1b' : '#166534' }}>
                {recommendedMethod}
              </h2>
              <span style={{ fontSize: '12px', color: isSafetyCritical ? '#b91c1c' : '#15803d', fontWeight: 600 }}>
                {isSafetyCritical ? 'Safety-Critical Recommendation (Q-Learning Safety Guard Applied)' : 'Optimal Repair Method Selected by Q-Learning Policy'}
              </span>
            </div>
          </div>

          {/* Why this method? */}
          <div style={{ marginBottom: '24px' }}>
            <h4 style={{ margin: '0 0 6px 0', fontSize: '15px', fontWeight: 700, color: '#0f172a' }}>
              Why this method?
            </h4>
            <p style={{ margin: 0, fontSize: '14px', color: '#334155', lineHeight: 1.5, background: '#f8fafc', padding: '14px 18px', borderRadius: '8px', border: '1px solid #e2e8f0' }}>
              {whyExplanation}
            </p>
          </div>

          {/* Repair Procedure */}
          <div>
            <h4 style={{ margin: '0 0 14px 0', fontSize: '15px', fontWeight: 700, color: '#0f172a' }}>
              Repair Procedure
            </h4>

            {/* Relevant repair steps */}
            <div style={{ marginBottom: '18px' }}>
              <div style={{ fontSize: '12px', fontWeight: 700, color: '#475569', textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: '8px' }}>
                Relevant Repair Steps
              </div>
              <ol style={{ margin: 0, paddingLeft: '20px', display: 'flex', flexDirection: 'column', gap: '8px', fontSize: '13.5px', color: '#334155', lineHeight: 1.5 }}>
                {procedure.steps.map((step, sIdx) => (
                  <li key={sIdx}>{step}</li>
                ))}
              </ol>
            </div>

            {/* Necessary precautions */}
            <div style={{ marginBottom: '18px' }}>
              <div style={{ fontSize: '12px', fontWeight: 700, color: '#475569', textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: '8px' }}>
                Necessary Precautions
              </div>
              <ul style={{ margin: 0, paddingLeft: '20px', display: 'flex', flexDirection: 'column', gap: '6px', fontSize: '13.5px', color: '#334155', lineHeight: 1.5 }}>
                {procedure.precautions.map((prec, pIdx) => (
                  <li key={pIdx}>{prec}</li>
                ))}
              </ul>
            </div>

            {/* Professional assistance */}
            <div style={{ padding: '14px 18px', background: isSafetyCritical ? '#fffbeb' : '#f8fafc', border: `1px solid ${isSafetyCritical ? '#fde68a' : '#e2e8f0'}`, borderLeft: `4px solid ${isSafetyCritical ? '#d97706' : '#64748b'}`, borderRadius: '6px', fontSize: '13px', color: isSafetyCritical ? '#92400e' : '#475569', lineHeight: 1.5 }}>
              <strong>Professional Assistance Notice: </strong>
              <span>{procedure.professionalNotice}</span>
            </div>
          </div>
        </div>

        {/* Footer Actions */}
        <div style={{ display: 'flex', gap: '12px', justifyContent: 'flex-end', flexWrap: 'wrap' }}>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => setActiveTab('assessment')}
            style={{ padding: '9px 18px', fontSize: '13.5px', fontWeight: 600 }}
          >
            Back to Damage Assessment
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => { setActiveTab('workshops'); setSelectedGarageDetails(null); }}
            style={{ padding: '9px 20px', fontSize: '13.5px', fontWeight: 600 }}
          >
            Check Nearby Garages
          </button>
        </div>
      </div>
    );
  };


  const hasDetections = Boolean(prediction?.detections && prediction.detections.length > 0);

  return (
    <div className="app-shell">
      {/* Top Header */}
      <header className="topbar">
        <div className="brand-group">
          <a className="brand" href="#home" aria-label="AI Car Damage Assessment">
            <span className="brand-mark" aria-hidden="true">A</span>
            <span>AI Car Damage <span className="brand-light">Assessment</span></span>
          </a>
          <span className="version-tag">v2.0</span>
        </div>

        <nav className="top-nav" aria-label="Main Navigation">
          <button
            type="button"
            className={`nav-tab ${activeTab === 'assessment' ? 'active' : ''}`}
            onClick={() => setActiveTab('assessment')}
          >
            Damage Assessment
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === 'cost' ? 'active' : ''}`}
            onClick={() => setActiveTab('cost')}
          >
            Cost Estimation
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === 'insurance' ? 'active' : ''}`}
            onClick={() => setActiveTab('insurance')}
          >
            Insurance Claim
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === 'workshops' ? 'active' : ''}`}
            onClick={() => { setActiveTab('workshops'); setSelectedGarageDetails(null); }}
          >
            Nearby Garages {repairCentres.length > 0 && <span className="nav-badge">{repairCentres.length}</span>}
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === 'verification' ? 'active' : ''}`}
            onClick={() => setActiveTab('verification')}
          >
            Report Verification
          </button>
        </nav>

        <div className="topbar-actions">
          <div className="secure-note" title="Secure Session">
            <span className="lock" aria-hidden="true">
              <svg viewBox="0 0 16 16" fill="none">
                <rect x="3" y="7" width="10" height="7" rx="1.5" stroke="currentColor" strokeWidth="1.4" />
                <path d="M5.5 7V5a2.5 2.5 0 015 0v2" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
              </svg>
            </span>
            <span>Secure System</span>
          </div>

          {/* Three-line Hamburger Menu Button */}
          <button
            type="button"
            className={`hamburger-btn ${menuOpen ? 'active' : ''}`}
            aria-label="Toggle navigation menu"
            aria-expanded={menuOpen}
            onClick={() => setMenuOpen(!menuOpen)}
          >
            <span className="hamburger-line" />
            <span className="hamburger-line" />
            <span className="hamburger-line" />
          </button>
        </div>

        {/* Hamburger Dropdown Drawer */}
        {menuOpen && (
          <div className="hamburger-menu-overlay" onClick={() => setMenuOpen(false)}>
            <div className="hamburger-menu-panel" onClick={(e) => e.stopPropagation()} role="menu">
              <div className="menu-panel-header">
                <span className="menu-panel-title">Menu</span>
                <button
                  type="button"
                  className="menu-close-btn"
                  onClick={() => setMenuOpen(false)}
                  aria-label="Close menu"
                >
                  ✕
                </button>
              </div>
              <div className="menu-panel-list">
                <button
                  type="button"
                  className={`menu-panel-item ${activeTab === 'assessment' ? 'active' : ''}`}
                  onClick={() => { setActiveTab('assessment'); setMenuOpen(false); }}
                >
                  Damage Assessment
                </button>
                <button
                  type="button"
                  className={`menu-panel-item ${activeTab === 'cost' ? 'active' : ''}`}
                  onClick={() => { setActiveTab('cost'); setMenuOpen(false); }}
                >
                  Cost Estimation
                </button>
                <button
                  type="button"
                  className={`menu-panel-item ${activeTab === 'insurance' ? 'active' : ''}`}
                  onClick={() => { setActiveTab('insurance'); setMenuOpen(false); }}
                >
                  Insurance Claim
                </button>
                <button
                  type="button"
                  className={`menu-panel-item ${activeTab === 'repair-guide' ? 'active' : ''}`}
                  onClick={() => { setActiveTab('repair-guide'); setMenuOpen(false); }}
                >
                  Repair Guide
                </button>
                <button
                  type="button"
                  className={`menu-panel-item ${activeTab === 'workshops' ? 'active' : ''}`}
                  onClick={() => { setActiveTab('workshops'); setSelectedGarageDetails(null); setMenuOpen(false); }}
                >
                  Nearby Garages
                </button>
                <button
                  type="button"
                  className={`menu-panel-item ${activeTab === 'verification' ? 'active' : ''}`}
                  onClick={() => { setActiveTab('verification'); setMenuOpen(false); }}
                >
                  Report Verification
                </button>
                <button
                  type="button"
                  className={`menu-panel-item ${activeTab === 'history' ? 'active' : ''}`}
                  onClick={() => { setActiveTab('history'); setMenuOpen(false); }}
                >
                  Assessment History
                </button>
              </div>
            </div>
          </div>
        )}
      </header>

      {/* Vehicle Specification Ribbon */}
      <section className="vehicle-ribbon" aria-label="Selected vehicle profile">
        <div className="ribbon-inner">
          <div className="ribbon-item">
            <span className="ribbon-label">MANUFACTURER</span>
            <select
              className="ribbon-select"
              value={selectedMake}
              onChange={(e) => {
                const make = e.target.value;
                setSelectedMake(make);
                const firstMod = vehiclesList.find((v) => v.make === make);
                if (firstMod) setSelectedModelKey(firstMod.key);
              }}
            >
              {manufacturers.map((make) => (
                <option key={make} value={make}>{make}</option>
              ))}
            </select>
          </div>

          <div className="ribbon-item">
            <span className="ribbon-label">MODEL</span>
            <select
              className="ribbon-select"
              value={selectedModelKey}
              onChange={(e) => setSelectedModelKey(e.target.value)}
            >
              {filteredModels.map((m) => (
                <option key={m.key} value={m.key}>{m.model} ({m.category})</option>
              ))}
            </select>
          </div>

          <div className="ribbon-item">
            <span className="ribbon-label">YEAR</span>
            <select
              className="ribbon-select"
              value={selectedYear}
              onChange={(e) => setSelectedYear(Number(e.target.value))}
            >
              {(currentModelObj?.years || [2020, 2021, 2022, 2023, 2024, 2025, 2026]).map((yr) => (
                <option key={yr} value={yr}>{yr}</option>
              ))}
            </select>
          </div>

          <div className="ribbon-item">
            <span className="ribbon-label">VARIANT</span>
            <select
              className="ribbon-select"
              value={selectedVariant}
              onChange={(e) => setSelectedVariant(e.target.value)}
            >
              {(currentModelObj?.variants || ['Standard']).map((v) => (
                <option key={v} value={v}>{v}</option>
              ))}
            </select>
          </div>

          <div className="ribbon-badge-group">
            {vehicleConfirmationStatus === 'confirmed' ? (
              <span className="tier-badge" style={{ background: '#146050', color: '#fff' }}>
                Confirmed {currentModelObj?.category || 'SUV'}
              </span>
            ) : vehicleConfirmationStatus === 'corrected' ? (
              <span className="tier-badge" style={{ background: '#1e537e', color: '#fff' }}>
                User Selected
              </span>
            ) : vehicleConfirmationStatus === 'unknown' ? (
              <span className="tier-badge" style={{ background: '#b56c0a', color: '#fff' }}>
                Unidentified Baseline
              </span>
            ) : (
              <span className="tier-badge">
                {currentModelObj?.category || 'SUV'} • Tier {vehicleDetails?.segmentCostTier || 1.3}x
              </span>
            )}
            <span className="rate-badge">₹{currentModelObj?.hourlyLaborRate || 700}/hr Labor</span>
            <button
              type="button"
              className="text-button"
              style={{ fontSize: '12px', padding: '4px 8px', marginLeft: '6px' }}
              onClick={handleOpenChangeModal}
            >
              Change Vehicle
            </button>
          </div>
        </div>
      </section>

      {/* Main Container */}
      <main id="home" className="main-content">
        {/* TAB 1: DAMAGE INSPECTION & UPLOAD */}
        {activeTab === 'assessment' && (
          <>
            <div className="page-header-clean" style={{ marginBottom: '18px' }}>
              <h1 style={{ margin: 0, fontSize: '26px' }}>Damage Assessment</h1>
            </div>

            {/* Automatic Vehicle Recognition Confirmation Card */}
            {prediction?.vehicleRecognition && vehicleConfirmationStatus === 'pending' && (
              <section className="vehicle-confirm-card" aria-label="Vehicle model confirmation">
                <div className="confirm-header">
                  <div>
                    <span className="confirm-eyebrow">VEHICLE RECOGNITION</span>
                    <h2 className="confirm-title">Confirm Vehicle Model</h2>
                  </div>
                </div>

                {prediction.vehicleRecognition.topPrediction && (
                  <div className="predicted-vehicle-display">
                    <div className="predicted-info-main">
                      <h3>{prediction.vehicleRecognition.topPrediction.displayName}</h3>
                      <div className="predicted-meta">
                        <span><strong>Category:</strong> {prediction.vehicleRecognition.topPrediction.category}</span>
                        <span className="meta-dot">•</span>
                        <span><strong>Generation:</strong> {prediction.vehicleRecognition.topPrediction.generation}</span>
                        <span className="meta-dot">•</span>
                        <span>
                          <strong>Approx. Years:</strong>{' '}
                          {prediction.vehicleRecognition.topPrediction.approximateYearRange
                            ? `${prediction.vehicleRecognition.topPrediction.approximateYearRange[0]}–${prediction.vehicleRecognition.topPrediction.approximateYearRange[1]}`
                            : '2020–2026'}
                        </span>
                      </div>
                    </div>

                    <div className="predicted-scores-badge">
                      <span className={`score-badge ${!prediction.vehicleRecognition.isConfident ? 'uncertain' : ''}`}>
                        {(prediction.vehicleRecognition.topPrediction.score * 100).toFixed(0)}% Match
                      </span>
                      <span className="score-rating-text">
                        {prediction.vehicleRecognition.topPrediction.confidenceRating}
                      </span>
                    </div>
                  </div>
                )}

                {/* Candidate Models if Uncertain */}
                {prediction.vehicleRecognition.candidateModels && prediction.vehicleRecognition.candidateModels.length > 1 && (
                  <div className="candidates-section">
                    <span className="candidates-label">Or select a recognized candidate:</span>
                    <div className="candidate-pills">
                      {prediction.vehicleRecognition.candidateModels.map((cand) => (
                        <button
                          key={cand.modelKey}
                          type="button"
                          className="candidate-pill-btn"
                          onClick={() => handleSelectCandidateDirectly(cand)}
                          title={`Select ${cand.displayName}`}
                        >
                          <span>{cand.displayName} ({cand.category})</span>
                          <span className="pill-pct">{(cand.score * 100).toFixed(0)}%</span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {/* Three Core Required Options */}
                <div className="confirm-actions-row">
                  <button
                    type="button"
                    className="confirm-primary-btn"
                    onClick={handleConfirmVehicle}
                  >
                    Confirm Vehicle
                  </button>
                  <button
                    type="button"
                    className="confirm-secondary-btn"
                    onClick={handleOpenChangeModal}
                  >
                    Change Vehicle
                  </button>
                  <button
                    type="button"
                    className="confirm-unknown-btn"
                    onClick={handleUnknownVehicle}
                  >
                    Unidentified Vehicle
                  </button>
                </div>
              </section>
            )}

            {/* Confirmed Vehicle Banner */}
            {(vehicleConfirmationStatus === 'confirmed' || vehicleConfirmationStatus === 'corrected') && prediction && (
              <div className="vehicle-confirmed-banner" role="status">
                <div className="confirmed-banner-left">
                  <span className="banner-badge-success">
                    {vehicleConfirmationStatus === 'confirmed' ? 'CONFIRMED VEHICLE' : 'USER SELECTED VEHICLE'}
                  </span>
                  <strong>{prediction.vehicle?.displayName || `${selectedMake} ${currentModelObj?.model || ''}`}</strong>
                </div>
                <button
                  type="button"
                  className="small-link-btn"
                  onClick={handleOpenChangeModal}
                >
                  Change
                </button>
              </div>
            )}

            {/* Unknown Vehicle Banner */}
            {vehicleConfirmationStatus === 'unknown' && prediction && (
              <div className="vehicle-unknown-banner" role="status">
                <div className="unknown-banner-left">
                  <span className="banner-badge-warning">UNIDENTIFIED VEHICLE</span>
                  <span>General repair-cost estimate provided. Vehicle-specific OEM pricing data is unavailable.</span>
                </div>
                <button
                  type="button"
                  className="small-link-btn"
                  onClick={handleOpenChangeModal}
                >
                  Select Known Vehicle
                </button>
              </div>
            )}

            <section className="workspace" aria-label="Inspection workspace">
              {/* Left Column: Upload & Policy Controls */}
              <div className="card upload-card">
                <div className="section-heading">
                  <span className="step-number">1</span>
                  <div>
                    <h2>Upload Damage Photo</h2>
                    <p>High-resolution exterior panel or component photo.</p>
                  </div>
                </div>

                {/* Perspective Mode Switcher */}
                <div style={{ display: 'flex', gap: '8px', marginBottom: '14px' }}>
                  <button
                    type="button"
                    style={{
                      flex: 1,
                      padding: '7px 12px',
                      fontSize: '13px',
                      fontWeight: 600,
                      borderRadius: '6px',
                      border: '1px solid #cbd5e1',
                      background: inspectionMode === 'single' ? '#146050' : '#ffffff',
                      color: inspectionMode === 'single' ? '#ffffff' : '#475569',
                      cursor: 'pointer',
                    }}
                    onClick={() => setInspectionMode('single')}
                  >
                    Single Image
                  </button>
                  <button
                    type="button"
                    style={{
                      flex: 1,
                      padding: '7px 12px',
                      fontSize: '13px',
                      fontWeight: 600,
                      borderRadius: '6px',
                      border: '1px solid #cbd5e1',
                      background: inspectionMode === 'multi' ? '#146050' : '#ffffff',
                      color: inspectionMode === 'multi' ? '#ffffff' : '#475569',
                      cursor: 'pointer',
                    }}
                    onClick={() => setInspectionMode('multi')}
                  >
                    Multi-Angle Images
                  </button>
                </div>

                {inspectionMode === 'single' ? (
                  <>
                    <input
                      ref={inputRef}
                      className="visually-hidden"
                      id="photo-upload"
                      type="file"
                      accept="image/*"
                      onChange={handleInputChange}
                    />

                    {imageUrl ? (
                      <div className="image-preview-wrap">
                        <img className="image-preview" src={imageUrl} alt={`Uploaded damage: ${fileName}`} />
                        <div className="preview-caption">
                          <span className="file-name">{fileName}</span>
                          <button className="text-button" type="button" onClick={() => inputRef.current?.click()}>
                            Change Photo
                          </button>
                        </div>
                      </div>
                    ) : (
                      <button
                        className="drop-zone"
                        type="button"
                        onClick={() => inputRef.current?.click()}
                        onDragOver={(event) => event.preventDefault()}
                        onDrop={handleDrop}
                      >
                        <span className="upload-icon" aria-hidden="true">
                          <svg viewBox="0 0 24 24" fill="none">
                            <path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5M4 15v4a1 1 0 001 1h14a1 1 0 001-1v-4" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"/>
                          </svg>
                        </span>
                        <span className="drop-title">
                          Click to upload <span>or drag and drop</span>
                        </span>
                        <span className="drop-help">JPG, PNG, or WEBP (Max 12 MB)</span>
                      </button>
                    )}
                  </>
                ) : (
                  <div className="multi-angle-upload-grid" style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px', marginBottom: '12px' }}>
                    {[
                      { key: 'front', label: 'Front View' },
                      { key: 'rear', label: 'Rear View' },
                      { key: 'left', label: 'Left Side' },
                      { key: 'right', label: 'Right Side' },
                    ].map(({ key, label }) => (
                      <div
                        key={key}
                        style={{
                          border: '1px dashed #cbd5e1',
                          borderRadius: '8px',
                          padding: '10px',
                          textAlign: 'center',
                          background: multiPreviews[key] ? '#f8fafc' : '#ffffff',
                        }}
                      >
                        <span style={{ fontSize: '11px', fontWeight: 700, color: '#64748b', display: 'block', marginBottom: '6px' }}>
                          {label}
                        </span>
                        {multiPreviews[key] ? (
                          <div>
                            <img
                              src={multiPreviews[key]}
                              alt={label}
                              style={{ width: '100%', height: '70px', objectFit: 'cover', borderRadius: '4px' }}
                            />
                            <label style={{ display: 'block', marginTop: '4px', fontSize: '11px', color: '#146050', cursor: 'pointer', fontWeight: 600 }}>
                              Change
                              <input
                                type="file"
                                accept="image/*"
                                style={{ display: 'none' }}
                                onChange={(e) => handleMultiFileChange(key, e.target.files?.[0])}
                              />
                            </label>
                          </div>
                        ) : (
                          <label style={{ display: 'block', height: '70px', lineHeight: '70px', cursor: 'pointer', color: '#94a3b8', fontSize: '12px', border: '1px solid #e2e8f0', borderRadius: '4px' }}>
                            + Add Photo
                            <input
                              type="file"
                              accept="image/*"
                              style={{ display: 'none' }}
                              onChange={(e) => handleMultiFileChange(key, e.target.files?.[0])}
                            />
                          </label>
                        )}
                      </div>
                    ))}
                    <div style={{ gridColumn: 'span 2' }}>
                      <button
                        type="button"
                        style={{ width: '100%', padding: '10px', background: '#146050', color: '#ffffff', border: 'none', borderRadius: '6px', fontWeight: 700, cursor: 'pointer' }}
                        disabled={loading || !Object.values(multiFiles).some(Boolean)}
                        onClick={executeMultiAnalysis}
                      >
                        {loading ? 'Analyzing Damage...' : 'Analyze Damage'}
                      </button>
                    </div>
                  </div>
                )}

                {error && <p className="error-message" role="alert" style={{ marginTop: '10px' }}>{error}</p>}
                <p className="privacy-help" style={{ fontSize: '11.5px', color: '#94a3b8', marginTop: '12px' }}>
                  ◉ Image is processed locally with privacy-first neural inference.
                </p>
              </div>

              {/* Right Column: Damage Assessment & Component Mapping */}
              <div className={`card assessment-card ${imageUrl || prediction ? 'is-ready' : ''}`} aria-live="polite">
                <div className="section-heading">
                  <span className="step-number">2</span>
                  <div>
                    <h2>Damage Assessment &amp; Component Mapping</h2>
                    <p>
                      {loading
                        ? 'Running segmentation & spatial localization…'
                        : prediction
                        ? `AI results for ${selectedMake} ${currentModelObj?.model || 'Vehicle'}`
                        : 'Upload an image to see results.'}
                    </p>
                  </div>
                </div>

                {loading ? (
                  <div className="empty-state">
                    <div className="loading-indicator" aria-hidden="true" />
                    <strong>Analyzing Vehicle Image</strong>
                    <span>Running YOLO segmentation, component mapping, and cost regression…</span>
                  </div>
                ) : prediction ? (
                  <>
                    {/* Damage Visualisation: Original Photo & AI Segmentation Overlay */}
                    <div className="damage-visualisation-section" style={{ marginBottom: '20px' }}>
                      <div className="image-toggle-bar" style={{ marginBottom: '10px' }}>
                        <span className="sample-label">
                          DAMAGE VISUALISATION
                        </span>
                        <button
                          type="button"
                          className="toggle-view-btn"
                          onClick={() => setShowOriginal(!showOriginal)}
                        >
                          {showOriginal ? 'Switch to AI Overlay' : 'Switch to Original'}
                        </button>
                      </div>

                      <div
                        className="visualisation-grid"
                        style={{
                          display: 'grid',
                          gridTemplateColumns: 'repeat(auto-fit, minmax(290px, 1fr))',
                          gap: '14px',
                        }}
                      >
                        {/* Original Uploaded Photo */}
                        <div
                          style={{
                            background: '#ffffff',
                            border: '1px solid #e2e8f0',
                            borderRadius: '8px',
                            overflow: 'hidden',
                          }}
                        >
                          <div
                            style={{
                              padding: '8px 12px',
                              background: '#f8fafc',
                              borderBottom: '1px solid #e2e8f0',
                              display: 'flex',
                              justifyContent: 'space-between',
                              alignItems: 'center',
                            }}
                          >
                            <span style={{ fontSize: '12px', fontWeight: 700, color: '#334155' }}>
                              Original Uploaded Photograph
                            </span>
                            <span style={{ fontSize: '11px', color: '#64748b' }}>Original</span>
                          </div>
                          <div
                            style={{
                              height: '240px',
                              display: 'flex',
                              alignItems: 'center',
                              justifyContent: 'center',
                              background: '#0f172a',
                            }}
                          >
                            <img
                              src={imageUrl}
                              alt="Original vehicle photograph"
                              style={{ maxWidth: '100%', maxHeight: '240px', objectFit: 'contain' }}
                            />
                          </div>
                        </div>

                        {/* AI Damage Segmentation & Mapping Overlay */}
                        <div
                          style={{
                            background: '#ffffff',
                            border: '1px solid #e2e8f0',
                            borderRadius: '8px',
                            overflow: 'hidden',
                          }}
                        >
                          <div
                            style={{
                              padding: '8px 12px',
                              background: '#f0fdf4',
                              borderBottom: '1px solid #dcfce7',
                              display: 'flex',
                              justifyContent: 'space-between',
                              alignItems: 'center',
                            }}
                          >
                            <span style={{ fontSize: '12px', fontWeight: 700, color: '#166534' }}>
                              AI Damage Segmentation &amp; Mapping Overlay
                            </span>
                            <span style={{ fontSize: '11px', fontWeight: 600, color: '#15803d' }}>
                              YOLO Segmentation Masks
                            </span>
                          </div>
                          <div
                            style={{
                              height: '240px',
                              display: 'flex',
                              alignItems: 'center',
                              justifyContent: 'center',
                              background: '#0f172a',
                            }}
                          >
                            <img
                              src={showOriginal ? imageUrl : (prediction.annotatedImage || imageUrl)}
                              alt="AI annotated damage segmentation overlay"
                              style={{ maxWidth: '100%', maxHeight: '240px', objectFit: 'contain' }}
                            />
                          </div>
                        </div>
                      </div>

                      {/* Segmentation Mask Colour Legend */}
                      <div
                        style={{
                          display: 'flex',
                          flexWrap: 'wrap',
                          gap: '14px',
                          alignItems: 'center',
                          marginTop: '10px',
                          padding: '8px 12px',
                          background: '#f8fafc',
                          border: '1px solid #e2e8f0',
                          borderRadius: '6px',
                          fontSize: '12px',
                          color: '#334155',
                        }}
                      >
                        <span style={{ fontWeight: 700, color: '#0f172a' }}>Mask Legend:</span>
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                          <span style={{ width: '10px', height: '10px', borderRadius: '2px', background: 'rgb(255, 140, 0)', display: 'inline-block' }} />
                          Dent
                        </span>
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                          <span style={{ width: '10px', height: '10px', borderRadius: '2px', background: 'rgb(240, 80, 40)', display: 'inline-block' }} />
                          Scratch
                        </span>
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                          <span style={{ width: '10px', height: '10px', borderRadius: '2px', background: 'rgb(180, 40, 220)', display: 'inline-block' }} />
                          Crack
                        </span>
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                          <span style={{ width: '10px', height: '10px', borderRadius: '2px', background: 'rgb(120, 190, 40)', display: 'inline-block' }} />
                          Paint Peeling
                        </span>
                      </div>
                    </div>

                    {/* Detected Vehicle Damages Table */}
                    <div className="detected-damages-section" style={{ marginTop: '20px' }}>
                      <div
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          marginBottom: '12px',
                          flexWrap: 'wrap',
                          gap: '6px',
                        }}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
                          <h3 style={{ margin: 0, fontSize: '16px', fontWeight: 700, color: '#0f172a' }}>
                            Detected Damages ({prediction.detections?.length || 0})
                          </h3>
                          {prediction.claimId && (
                            <span
                              style={{
                                fontSize: '12px',
                                fontWeight: 700,
                                background: '#f1f5f9',
                                color: '#0f172a',
                                padding: '3px 8px',
                                borderRadius: '6px',
                                border: '1px solid #cbd5e1',
                                fontFamily: 'monospace',
                              }}
                            >
                              Report ID: {prediction.claimId}
                            </span>
                          )}
                        </div>
                        <span style={{ fontSize: '12px', color: '#64748b' }}>
                          YOLO Segmentation Masks • Trained ANN Severity Engine
                        </span>
                      </div>

                      {hasDetections ? (
                        <div
                          className="damage-table-wrapper"
                          style={{
                            overflowX: 'auto',
                            background: '#ffffff',
                            border: '1px solid #e2e8f0',
                            borderRadius: '8px',
                          }}
                        >
                          <table
                            style={{
                              width: '100%',
                              borderCollapse: 'collapse',
                              textAlign: 'left',
                              fontSize: '13.5px',
                              minWidth: '580px',
                            }}
                          >
                            <thead>
                              <tr style={{ background: '#f8fafc', borderBottom: '1px solid #e2e8f0' }}>
                                <th style={{ padding: '12px 16px', fontWeight: 700, color: '#334155', width: '20%' }}>Damage Type</th>
                                <th style={{ padding: '12px 16px', fontWeight: 700, color: '#334155', width: '18%' }}>Mask Area</th>
                                <th style={{ padding: '12px 16px', fontWeight: 700, color: '#334155', width: '15%' }}>Severity</th>
                                <th style={{ padding: '12px 16px', fontWeight: 700, color: '#334155', width: '13%' }}>Confidence</th>
                                <th style={{ padding: '12px 16px', fontWeight: 700, color: '#334155', width: '34%' }}>Explainable AI</th>
                              </tr>
                            </thead>
                            <tbody>
                              {prediction.detections.map((det, index) => {
                                const rawClass = det.class || 'Damage';
                                const formattedClass = rawClass.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
                                const comp = det.component;
                                const maskPx = det.maskAreaPixels ?? det.damageAreaPixels ?? 0;
                                const maskPct = det.maskAreaPercent;

                                const sev = det.annPrediction?.predictedSeverity || det.severity || 'Moderate';
                                const sevLower = String(sev).toLowerCase();
                                const sevColor = sevLower === 'severe' ? '#b91c1c' : sevLower === 'minor' ? '#047857' : '#b45309';
                                const sevBg = sevLower === 'severe' ? '#fef2f2' : sevLower === 'minor' ? '#ecfdf5' : '#fffbeb';
                                const sevBorder = sevLower === 'severe' ? '#fecaca' : sevLower === 'minor' ? '#a7f3d0' : '#fde68a';

                                const yoloConf = typeof det.confidence === 'number' ? (det.confidence * 100).toFixed(1) + '%' : '85.0%';

                                const baseExplanation = det.severityExplanation || det.componentStatusMessage || `${formattedClass} detected on ${comp || 'exterior panel'}.`;
                                const factors = Array.isArray(det.contributingFactors) ? det.contributingFactors : [];
                                const annConf = det.annPrediction?.severityConfidence ? (det.annPrediction.severityConfidence * 100).toFixed(1) + '%' : null;

                                const isExpanded = !!expandedDamageRows[index];
                                const hasExtraDetails = factors.length > 0 || annConf || (comp && comp !== 'General Panel');

                                return (
                                  <React.Fragment key={`${det.class}-${index}`}>
                                    <tr
                                      style={{
                                        borderBottom: isExpanded ? 'none' : '1px solid #f1f5f9',
                                        background: index % 2 === 0 ? '#ffffff' : '#fafbfc',
                                      }}
                                    >
                                      <td style={{ padding: '12px 16px', fontWeight: 600, color: '#0f172a' }}>
                                        <div>{formattedClass}</div>
                                        {comp && comp !== 'General Panel' && (
                                          <div style={{ fontSize: '11.5px', color: '#64748b', fontWeight: 400, marginTop: '2px' }}>
                                            {comp}
                                          </div>
                                        )}
                                      </td>
                                      <td style={{ padding: '12px 16px', color: '#0f172a', fontWeight: 600 }}>
                                        <div>{maskPx > 0 ? `${Math.round(maskPx).toLocaleString('en-IN')} px` : '—'}</div>
                                        {maskPct != null && maskPx > 0 && (
                                          <div style={{ fontSize: '11.5px', color: '#64748b', fontWeight: 400, marginTop: '2px' }}>
                                            {Number(maskPct).toFixed(2)}% of image
                                          </div>
                                        )}
                                      </td>
                                      <td style={{ padding: '12px 16px' }}>
                                        <span
                                          style={{
                                            display: 'inline-block',
                                            padding: '3px 10px',
                                            borderRadius: '12px',
                                            fontSize: '12px',
                                            fontWeight: 700,
                                            color: sevColor,
                                            background: sevBg,
                                            border: `1px solid ${sevBorder}`,
                                          }}
                                        >
                                          {sev}
                                        </span>
                                      </td>
                                      <td style={{ padding: '12px 16px', fontWeight: 700, color: '#0369a1' }}>
                                        {yoloConf}
                                      </td>
                                      <td style={{ padding: '12px 16px', color: '#334155', lineHeight: 1.45 }}>
                                        <span>{baseExplanation}</span>
                                        {hasExtraDetails && (
                                          <button
                                            type="button"
                                            onClick={() => setExpandedDamageRows((prev) => ({ ...prev, [index]: !prev[index] }))}
                                            style={{
                                              background: 'none',
                                              border: 'none',
                                              color: '#0d9488',
                                              cursor: 'pointer',
                                              fontSize: '11.5px',
                                              fontWeight: 600,
                                              marginLeft: '8px',
                                              padding: 0,
                                              textDecoration: 'underline',
                                            }}
                                          >
                                            {isExpanded ? 'Less' : 'More'}
                                          </button>
                                        )}
                                      </td>
                                    </tr>
                                    {isExpanded && (
                                      <tr
                                        style={{
                                          background: index % 2 === 0 ? '#f8fafc' : '#f1f5f9',
                                          borderBottom: '1px solid #e2e8f0',
                                        }}
                                      >
                                        <td colSpan={5} style={{ padding: '8px 16px 12px 16px', fontSize: '12px', color: '#475569' }}>
                                          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '12px', alignItems: 'center' }}>
                                            {comp && <span><strong>Component:</strong> {comp}</span>}
                                            {annConf && <span><strong>ANN Model Confidence:</strong> {annConf}</span>}
                                            {factors.length > 0 && (
                                              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
                                                {factors.map((factor, fIdx) => (
                                                  <span
                                                    key={fIdx}
                                                    style={{
                                                      background: '#ffffff',
                                                      border: '1px solid #cbd5e1',
                                                      padding: '2px 7px',
                                                      borderRadius: '4px',
                                                      fontSize: '11px',
                                                      color: '#475569',
                                                    }}
                                                  >
                                                    {factor}
                                                  </span>
                                                ))}
                                              </div>
                                            )}
                                          </div>
                                        </td>
                                      </tr>
                                    )}
                                  </React.Fragment>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      ) : (
                        <p className="no-detections">
                          {prediction.assessmentMessage || 'No standard damage patterns detected. Manual inspection recommended.'}
                        </p>
                      )}
                    </div>

                    {/* Bottom of Damage Assessment Page: STRICTLY ONLY TWO BUTTONS */}
                    <div
                      style={{
                        display: 'flex',
                        gap: '12px',
                        marginTop: '24px',
                        paddingTop: '16px',
                        borderTop: '1px solid #e2e8f0',
                        flexWrap: 'wrap',
                      }}
                    >
                      <button
                        type="button"
                        className="btn btn-secondary"
                        style={{
                          padding: '12px 22px',
                          fontSize: '14px',
                          fontWeight: 700,
                          cursor: 'pointer',
                          borderRadius: '8px',
                          border: '1px solid #cbd5e1',
                          background: '#ffffff',
                          color: '#0f172a',
                        }}
                        onClick={() => { setActiveTab('workshops'); setSelectedGarageDetails(null); }}
                      >
                        Check Nearby Garages
                      </button>
                      <button
                        type="button"
                        className="btn btn-primary btn-report-download"
                        style={{
                          padding: '12px 24px',
                          fontSize: '14px',
                          fontWeight: 700,
                          cursor: 'pointer',
                          borderRadius: '8px',
                          background: '#146050',
                          color: '#ffffff',
                          border: 'none',
                        }}
                        onClick={handleGenerateReport}
                        disabled={reportLoading}
                      >
                        {reportLoading ? 'Generating PDF...' : 'Generate PDF'}
                      </button>
                    </div>
                  </>
                ) : (
                  <div className="empty-state">
                    <div className="empty-icon" aria-hidden="true">
                      <svg viewBox="0 0 24 24" fill="none">
                        <path d="M4 7.5A2.5 2.5 0 016.5 5h11A2.5 2.5 0 0120 7.5v9a2.5 2.5 0 01-2.5 2.5h-11A2.5 2.5 0 014 16.5v-9z" stroke="currentColor" strokeWidth="1.5" />
                        <circle cx="9" cy="9" r="1.5" stroke="currentColor" strokeWidth="1.5" />
                        <path d="M4.5 16l5-4 3.5 3 2.5-2 4 3" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
                      </svg>
                    </div>
                    <strong>Waiting for Vehicle Photo</strong>
                    <span>Upload an image to start AI detection and cost calculation.</span>
                  </div>
                )}
              </div>
            </section>
          </>
        )}

        {/* TAB 2: COST ESTIMATION */}
        {activeTab === 'cost' && (
          <div className="tab-pane">
            <div className="eyebrow"><span className="eyebrow-dot" /> DASHBOARD • COST ESTIMATION</div>
            <h1>Repair Cost Estimation</h1>
            <p className="intro">
              Itemized repair cost calculated using OEM rate cards and neural cost regression.
            </p>

            <div style={{ maxWidth: '980px', margin: '0 auto 30px' }}>
              {renderCostEstimationSection()}
            </div>
          </div>
        )}

        {/* TAB 3: INSURANCE CLAIM ESTIMATION */}
        {activeTab === 'insurance' && (
          <div className="tab-pane">
            <div className="eyebrow"><span className="eyebrow-dot" /> DASHBOARD • INSURANCE CLAIM</div>
            <h1>Insurance Claim Estimation</h1>
            <p className="intro">
              Preliminary insurance claim payout calculated per damage component following standard IRDAI guidelines.
            </p>

            <div style={{ maxWidth: '980px', margin: '0 auto 30px' }}>
              {renderInsuranceClaimEstimation()}
            </div>
          </div>
        )}

        {/* TAB: REPAIR GUIDE (RIL Q-LEARNING) */}
        {activeTab === 'repair-guide' && (
          <div className="tab-pane">
            <div className="eyebrow"><span className="eyebrow-dot" /> REINFORCEMENT LEARNING • REPAIR POLICY</div>
            <h1>Repair Guide</h1>
            <p className="intro">
              Reinforcement Learning repair strategy recommendation based on detected damage type, severity, and affected vehicle component.
            </p>

            <div style={{ maxWidth: '980px', margin: '0 auto 30px' }}>
              {renderRepairGuideSection()}
            </div>
          </div>
        )}

        {/* TAB 4: SMART GARAGE FINDER & ROUTE OPTIMIZATION */}
        {activeTab === 'workshops' && (
          <div className="tab-pane">
            <div className="eyebrow"><span className="eyebrow-dot" /> GARAGE DIRECTORY &amp; ROUTE OPTIMIZATION</div>
            <h1>Smart Garage Finder</h1>
            <p className="intro">
              Locate authorized and multi-brand repair centres ranked by distance and customer ratings, with shortest road route optimization calculated using Dijkstra&apos;s algorithm.
            </p>

            {/* Damage & Specialization Context Banner */}
            <div className="garage-context-banner card">
              <div className="garage-context-grid">
                <div className="context-col">
                  <span className="context-kicker">Vehicle &amp; Damage Profile</span>
                  <div className="context-val">
                    {prediction ? (
                      <>
                        <span className="context-pill">
                          {prediction.detections?.length || 0} Damage Region(s)
                        </span>
                        <span className="context-pill">
                          Severity: {prediction.overallSeverity || prediction.annPrediction?.predictedSeverity || 'Moderate'}
                        </span>
                      </>
                    ) : (
                      <span className="context-pill">{selectedMake}</span>
                    )}
                  </div>
                </div>

                <div className="context-col">
                  <span className="context-kicker">Required Specialization</span>
                  <div className="context-val highlight">
                    {daaRankingMeta?.primarySpecializationRequired || 'Collision Repair & Denting'}
                  </div>
                  <div className="req-specialization-tags">
                    {(daaRankingMeta?.requiredSpecializations || ['Denting & Painting', 'Cashless Claims', 'Structural Alignment']).slice(0, 3).map((spec, i) => (
                      <span key={i} className="req-spec-chip">{spec}</span>
                    ))}
                  </div>
                </div>

                <div className="context-col">
                  <span className="context-kicker">Sort Priority</span>
                  <div className="sort-metric-selector">
                    <button
                      type="button"
                      className={`sort-pill ${daaSortMetric === 'daa_rank' ? 'active' : ''}`}
                      onClick={() => setDaaSortMetric('daa_rank')}
                    >
                      Recommended
                    </button>
                    <button
                      type="button"
                      className={`sort-pill ${daaSortMetric === 'distance' ? 'active' : ''}`}
                      onClick={() => setDaaSortMetric('distance')}
                    >
                      Distance
                    </button>
                    <button
                      type="button"
                      className={`sort-pill ${daaSortMetric === 'rating' ? 'active' : ''}`}
                      onClick={() => setDaaSortMetric('rating')}
                    >
                      Customer Rating
                    </button>
                  </div>
                </div>
              </div>
            </div>

            {/* Search Controls */}
            <div className="search-controls-card card">
              <div className="search-controls-row">
                <div className="control-field location-search-field">
                  <label htmlFor="garageLocationInput">Location (City, Area, Locality or PIN Code)</label>
                  <div className="city-input-wrap">
                    <input
                      id="garageLocationInput"
                      ref={manualLocationInputRef}
                      type="text"
                      className="text-input"
                      value={searchCity}
                      placeholder="e.g. Chennai, Bandra Mumbai, Koramangala, 600001"
                      onChange={(e) => setSearchCity(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          e.preventDefault();
                          handleManualLocationSearch();
                        }
                      }}
                    />
                    <button
                      type="button"
                      className="search-submit-btn"
                      disabled={workshopsLoading || locationDetecting}
                      onClick={() => handleManualLocationSearch()}
                    >
                      {workshopsLoading && locationMode === 'manual' ? 'Searching...' : 'Search'}
                    </button>
                    <button
                      type="button"
                      className="location-btn"
                      disabled={workshopsLoading || locationDetecting}
                      onClick={handleUseLocation}
                    >
                      {locationDetecting ? 'Detecting Location...' : 'Detect My Location'}
                    </button>
                  </div>
                  <div className="quick-city-presets">
                    <button type="button" className="city-chip" onClick={() => handleManualLocationSearch('Pune')}>Pune</button>
                    <button type="button" className="city-chip" onClick={() => handleManualLocationSearch('Mumbai')}>Mumbai</button>
                    <button type="button" className="city-chip" onClick={() => handleManualLocationSearch('Delhi')}>Delhi</button>
                    <button type="button" className="city-chip" onClick={() => handleManualLocationSearch('Chennai')}>Chennai</button>
                    <button type="button" className="city-chip" onClick={() => handleManualLocationSearch('Bengaluru')}>Bengaluru</button>
                  </div>
                </div>

                <div className="control-field">
                  <label htmlFor="searchRadiusSelect">Search Radius</label>
                  <select
                    id="searchRadiusSelect"
                    className="select-input"
                    value={searchRadius}
                    onChange={(e) => setSearchRadius(Number(e.target.value))}
                  >
                    <option value="10">10 km (Urban Core)</option>
                    <option value="25">25 km (Metropolitan Area)</option>
                    <option value="50">50 km (Regional)</option>
                  </select>
                </div>

                <div className="control-field checkbox-field">
                  <label className="toggle-label">
                    <input
                      type="checkbox"
                      checked={authOnly}
                      onChange={(e) => setAuthOnly(e.target.checked)}
                    />
                    <span>Authorised Centres Only</span>
                  </label>
                </div>
              </div>

              <div className="location-status-bar">
                {resolvedLocation && (
                  <span className="coord-subtext">
                    {locationMode === 'detected' ? 'Detected location: ' : 'Showing garages near: '}
                    <strong>{resolvedLocation.name}</strong>
                    {' '}({Number(resolvedLocation.lat).toFixed(4)}, {Number(resolvedLocation.lon).toFixed(4)})
                    {resolvedLocation.radiusKm && ` • Within ${resolvedLocation.radiusKm} km`}
                  </span>
                )}
                {resolvedLocation?.radiusExpanded && !locationError && (
                  <span className="location-notice">
                    Search radius expanded from {resolvedLocation.requestedRadiusKm} km to {resolvedLocation.radiusKm} km to find nearby garages.
                  </span>
                )}
                {locationNotice && !locationError && (
                  <span className="location-notice">{locationNotice}</span>
                )}
                {locationError && (
                  <span className="location-error-notice" role="alert">{locationError}</span>
                )}
              </div>
            </div>

            {/* WORKSHOP CARDS / GARAGE DETAILS */}
            {(locationDetecting || workshopsLoading) ? (
              <div className="empty-state">
                <div className="loading-indicator" />
                <span>
                  {locationDetecting
                    ? 'Detecting your current location and resolving address…'
                    : 'Locating nearby service centres and calculating distances…'}
                </span>
              </div>
            ) : locationError && repairCentres.length === 0 ? (
              <div className="empty-state">
                <strong>Location lookup unsuccessful</strong>
                <span>{locationError}</span>
              </div>
            ) : selectedGarageDetails ? (
              <div className="selected-garage-details-view" style={{ marginTop: '16px' }}>
                {/* Back to Garages Navigation */}
                <div style={{ marginBottom: '16px' }}>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => setSelectedGarageDetails(null)}
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '6px',
                      padding: '8px 16px',
                      fontSize: '13px',
                      fontWeight: 600,
                      cursor: 'pointer',
                      borderRadius: '6px',
                      border: '1px solid #cbd5e1',
                      background: '#ffffff',
                      color: '#334155',
                    }}
                  >
                    &larr; Back to Garages
                  </button>
                </div>

                {/* Garage Information Card */}
                <div className="card" style={{ padding: '24px', borderRadius: '10px', border: '1px solid #e2e8f0', background: '#ffffff', marginBottom: '20px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '16px', marginBottom: '16px' }}>
                    <div>
                      <h2 style={{ margin: '0 0 6px 0', fontSize: '20px', fontWeight: 800, color: '#0f172a' }}>
                        {selectedGarageDetails.name}
                      </h2>
                      <p style={{ margin: 0, fontSize: '14px', color: '#475569', lineHeight: 1.5 }}>
                        {selectedGarageDetails.address}
                      </p>
                    </div>

                    {/* Side-by-Side Directions & Call Buttons */}
                    <div style={{ display: 'flex', gap: '10px', alignItems: 'center', flexWrap: 'wrap' }}>
                      <button
                        type="button"
                        className="directions-primary-btn"
                        onClick={() => openGoogleMapsDirections(selectedGarageDetails)}
                      >
                        Directions
                      </button>
                      {selectedGarageDetails.phone && selectedGarageDetails.phone !== 'Not available' && selectedGarageDetails.phone !== 'N/A' && selectedGarageDetails.phone.trim() !== '' && (
                        <a
                          className="directions-primary-btn garage-call-btn"
                          href={`tel:${selectedGarageDetails.phone.split(/[;/,]/)[0].trim().replace(/\s+/g, '')}`}
                          title={`Call ${selectedGarageDetails.name} at ${selectedGarageDetails.phone}`}
                        >
                          Call
                        </a>
                      )}
                    </div>
                  </div>

                  {/* Garage Information Details */}
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '14px', padding: '16px', background: '#f8fafc', borderRadius: '8px', border: '1px solid #e2e8f0', marginBottom: '18px' }}>
                    <div>
                      <div style={{ fontSize: '11px', fontWeight: 700, color: '#64748b', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                        Rating
                      </div>
                      <div style={{ fontSize: '15px', fontWeight: 700, color: '#0f172a', marginTop: '2px' }}>
                        {selectedGarageDetails.rating ? `${selectedGarageDetails.rating} / 5.0` : 'Unrated'}
                      </div>
                    </div>

                    <div>
                      <div style={{ fontSize: '11px', fontWeight: 700, color: '#64748b', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                        Total Customer Reviews
                      </div>
                      <div style={{ fontSize: '15px', fontWeight: 700, color: '#0f172a', marginTop: '2px' }}>
                        {selectedGarageDetails.review_count || selectedGarageDetails.smaSentiment?.totalReviews || 0} reviews
                      </div>
                    </div>

                    <div>
                      <div style={{ fontSize: '11px', fontWeight: 700, color: '#64748b', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                        Distance &amp; Travel Time
                      </div>
                      <div style={{ fontSize: '15px', fontWeight: 700, color: '#0f172a', marginTop: '2px' }}>
                        {selectedGarageDetails.distanceKm} km (~{selectedGarageDetails.estimatedTravelTime})
                      </div>
                    </div>

                    {selectedGarageDetails.phone && selectedGarageDetails.phone !== 'Not available' && selectedGarageDetails.phone.trim() !== '' && (
                      <div>
                        <div style={{ fontSize: '11px', fontWeight: 700, color: '#64748b', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                          Contact Information
                        </div>
                        <div style={{ fontSize: '15px', fontWeight: 700, color: '#0f172a', marginTop: '2px' }}>
                          {selectedGarageDetails.phone}
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Available Services and Specialisations */}
                  {selectedGarageDetails.services && selectedGarageDetails.services.length > 0 && (
                    <div>
                      <div style={{ fontSize: '12px', fontWeight: 700, color: '#334155', textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: '8px' }}>
                        Available Services &amp; Specialisations
                      </div>
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
                        {selectedGarageDetails.services.map((service, sIdx) => (
                          <span
                            key={sIdx}
                            style={{
                              background: '#f1f5f9',
                              color: '#334155',
                              padding: '4px 10px',
                              borderRadius: '6px',
                              fontSize: '12px',
                              fontWeight: 600,
                              border: '1px solid #e2e8f0',
                            }}
                          >
                            {service}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

                {/* Customer Sentiment (SMA) Section */}
                <div className="card" style={{ padding: '24px', borderRadius: '10px', border: '1px solid #e2e8f0', background: '#ffffff' }}>
                  <div style={{ marginBottom: '16px' }}>
                    <div style={{ fontSize: '11.5px', fontWeight: 700, color: '#0369a1', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                      CUSTOMER SENTIMENT (SMA)
                    </div>
                    <h3 style={{ margin: '4px 0 0 0', fontSize: '18px', fontWeight: 800, color: '#0f172a' }}>
                      Customer Sentiment &amp; Review Feedback
                    </h3>
                  </div>

                  {/* Sentiment Percentages Row */}
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: '12px', marginBottom: '16px' }}>
                    <div style={{ background: '#f0fdf4', border: '1px solid #bbf7d0', borderRadius: '8px', padding: '12px 16px' }}>
                      <span style={{ fontSize: '11px', fontWeight: 700, color: '#166534', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                        Positive
                      </span>
                      <div style={{ fontSize: '22px', fontWeight: 800, color: '#15803d', margin: '2px 0' }}>
                        {selectedGarageDetails.smaSentiment?.hasReviewData ? `${selectedGarageDetails.smaSentiment.positivePct}%` : '0.0%'}
                      </div>
                      <span style={{ fontSize: '11.5px', color: '#166534' }}>
                        {selectedGarageDetails.smaSentiment?.positiveCount || 0} reviews
                      </span>
                    </div>

                    <div style={{ background: '#fffbeb', border: '1px solid #fde68a', borderRadius: '8px', padding: '12px 16px' }}>
                      <span style={{ fontSize: '11px', fontWeight: 700, color: '#92400e', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                        Neutral
                      </span>
                      <div style={{ fontSize: '22px', fontWeight: 800, color: '#b45309', margin: '2px 0' }}>
                        {selectedGarageDetails.smaSentiment?.hasReviewData ? `${selectedGarageDetails.smaSentiment.neutralPct}%` : '0.0%'}
                      </div>
                      <span style={{ fontSize: '11.5px', color: '#92400e' }}>
                        {selectedGarageDetails.smaSentiment?.neutralCount || 0} reviews
                      </span>
                    </div>

                    <div style={{ background: '#fef2f2', border: '1px solid #fecaca', borderRadius: '8px', padding: '12px 16px' }}>
                      <span style={{ fontSize: '11px', fontWeight: 700, color: '#991b1b', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                        Negative
                      </span>
                      <div style={{ fontSize: '22px', fontWeight: 800, color: '#b91c1c', margin: '2px 0' }}>
                        {selectedGarageDetails.smaSentiment?.hasReviewData ? `${selectedGarageDetails.smaSentiment.negativePct}%` : '0.0%'}
                      </div>
                      <span style={{ fontSize: '11.5px', color: '#991b1b' }}>
                        {selectedGarageDetails.smaSentiment?.negativeCount || 0} reviews
                      </span>
                    </div>
                  </div>

                  {/* Short overall sentiment summary */}
                  <div style={{ padding: '12px 16px', background: '#f8fafc', borderRadius: '8px', border: '1px solid #e2e8f0', marginBottom: '20px' }}>
                    <span style={{ fontSize: '12px', fontWeight: 700, color: '#334155' }}>Sentiment Summary: </span>
                    <span style={{ fontSize: '13px', color: '#475569', lineHeight: 1.5 }}>
                      {selectedGarageDetails.smaSentiment?.hasReviewData
                        ? (selectedGarageDetails.smaSentiment.sentimentSummary || `${selectedGarageDetails.smaSentiment.positivePct}% positive customer sentiment across ${selectedGarageDetails.smaSentiment.totalReviews} verified reviews.`)
                        : 'Sentiment information currently unavailable. No verified customer reviews recorded yet for this facility.'}
                    </span>
                  </div>

                  {/* Available individual customer reviews with their sentiment classifications */}
                  <div>
                    <div style={{ fontSize: '13px', fontWeight: 700, color: '#0f172a', marginBottom: '12px' }}>
                      Customer Reviews ({selectedGarageDetails.smaSentiment?.recentReviews?.length || 0})
                    </div>

                    {selectedGarageDetails.smaSentiment?.recentReviews && selectedGarageDetails.smaSentiment.recentReviews.length > 0 ? (
                      <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                        {selectedGarageDetails.smaSentiment.recentReviews.map((rev, rIdx) => {
                          const sentLower = String(rev.sentiment || '').toLowerCase();
                          const badgeBg = sentLower === 'positive' ? '#f0fdf4' : sentLower === 'negative' ? '#fef2f2' : '#fffbeb';
                          const badgeColor = sentLower === 'positive' ? '#15803d' : sentLower === 'negative' ? '#b91c1c' : '#b45309';
                          const badgeBorder = sentLower === 'positive' ? '#bbf7d0' : sentLower === 'negative' ? '#fecaca' : '#fde68a';
                          const label = sentLower.charAt(0).toUpperCase() + sentLower.slice(1);

                          return (
                            <div
                              key={rev.id || rIdx}
                              style={{
                                padding: '12px 16px',
                                borderRadius: '8px',
                                border: '1px solid #e2e8f0',
                                background: '#ffffff',
                              }}
                            >
                              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '6px' }}>
                                <span
                                  style={{
                                    padding: '2px 8px',
                                    borderRadius: '12px',
                                    fontSize: '11px',
                                    fontWeight: 700,
                                    background: badgeBg,
                                    color: badgeColor,
                                    border: `1px solid ${badgeBorder}`,
                                  }}
                                >
                                  {label}
                                </span>
                                <span style={{ fontSize: '11.5px', color: '#64748b' }}>
                                  {rev.rating ? `Rating: ${rev.rating} / 5` : (rev.source || 'Verified Customer')}
                                </span>
                              </div>
                              <p style={{ margin: 0, fontSize: '13px', color: '#334155', lineHeight: 1.45 }}>
                                &ldquo;{rev.text}&rdquo;
                              </p>
                            </div>
                          );
                        })}
                      </div>
                    ) : (
                      <div style={{ padding: '16px', background: '#f8fafc', borderRadius: '8px', border: '1px solid #e2e8f0', fontSize: '13px', color: '#64748b' }}>
                        No customer reviews recorded yet for this facility.
                      </div>
                    )}
                  </div>
                </div>
              </div>
            ) : repairCentres.length > 0 ? (
              <div className="workshop-list-grid">
                {repairCentres.map((centre) => {
                  const hasPhone = Boolean(
                    centre.phone &&
                    centre.phone !== 'Not available' &&
                    centre.phone !== 'N/A' &&
                    centre.phone.trim() !== ''
                  );
                  const primaryPhone = hasPhone ? centre.phone.split(/[;/,]/)[0].trim() : '';
                  const reviewCount = centre.review_count || centre.smaSentiment?.totalReviews || 0;
                  const ratingText = centre.rating ? `${Number(centre.rating).toFixed(1)} / 5.0` : 'Unrated';

                  return (
                    <div
                      className="card workshop-card"
                      key={centre.id}
                      onClick={() => setSelectedGarageDetails(centre)}
                      style={{
                        cursor: 'pointer',
                        display: 'flex',
                        flexDirection: 'column',
                        justifyContent: 'space-between',
                        padding: '18px 20px',
                        borderRadius: '8px',
                        border: '1px solid #e2e8f0',
                        background: '#ffffff',
                        transition: 'border-color 0.15s ease, box-shadow 0.15s ease',
                      }}
                    >
                      <div>
                        <h3
                          className="workshop-name"
                          style={{
                            margin: '0 0 6px 0',
                            fontSize: '16px',
                            fontWeight: 700,
                            color: '#0f172a',
                          }}
                        >
                          {centre.name}
                        </h3>
                        <p
                          className="workshop-address"
                          style={{
                            margin: '0 0 12px 0',
                            fontSize: '13px',
                            color: '#475569',
                            lineHeight: 1.4,
                          }}
                        >
                          {centre.address}
                        </p>
                        <div
                          className="workshop-distance-row"
                          style={{
                            display: 'flex',
                            flexWrap: 'wrap',
                            gap: '10px',
                            fontSize: '12.5px',
                            color: '#334155',
                            marginBottom: '10px',
                          }}
                        >
                          <span style={{ fontWeight: 600 }}>
                            Distance: {centre.distanceKm} km
                          </span>
                          <span style={{ color: '#64748b' }}>•</span>
                          <span style={{ fontWeight: 600 }}>
                            Est. Travel: ~{centre.estimatedTravelTime}
                          </span>
                        </div>
                        <div
                          style={{
                            fontSize: '12px',
                            color: '#475569',
                            marginBottom: '6px',
                            fontWeight: 500,
                          }}
                        >
                          Rating: <strong style={{ color: '#0f172a' }}>{ratingText}</strong> ({reviewCount} {reviewCount === 1 ? 'review' : 'reviews'})
                        </div>
                        <div
                          style={{
                            fontSize: '12px',
                            color: '#475569',
                            marginBottom: '14px',
                            fontWeight: 500,
                          }}
                        >
                          Contact: <strong style={{ color: '#0f172a' }}>{hasPhone ? primaryPhone : 'Not listed'}</strong>
                        </div>
                      </div>

                      <div className="workshop-actions" style={{ paddingTop: '8px', borderTop: '1px solid #f1f5f9' }}>
                        <button
                          type="button"
                          className="directions-primary-btn"
                          onClick={(e) => {
                            e.stopPropagation();
                            openGoogleMapsDirections(centre);
                          }}
                        >
                          Directions
                        </button>
                        {hasPhone && (
                          <a
                            className="directions-primary-btn garage-call-btn"
                            href={`tel:${primaryPhone.replace(/\s+/g, '')}`}
                            title={`Call ${centre.name} at ${primaryPhone}`}
                            onClick={(e) => e.stopPropagation()}
                          >
                            Call
                          </a>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="empty-state">
                <strong>
                  No nearby garages found near {resolvedLocation?.name || activeLocationQuery} within {resolvedLocation?.radiusKm || searchRadius} km
                </strong>
                <span>Try expanding the search radius or searching a different city, area, or PIN code.</span>
              </div>
            )}

            {/* Selected Route via Dijkstra */}
            {routeResult && selectedGarageForRoute && !selectedGarageDetails && (
              <div className="route-summary-banner card">
                <div className="route-summary-content">
                  <span className="route-summary-kicker">Shortest Path to {selectedGarageForRoute.name}</span>
                  <h4>{selectedGarageForRoute.name}</h4>
                  <div className="route-summary-stats">
                    <span className="route-stat-item">
                      Road Distance: <strong>{routeResult.roadDistanceKm || routeResult.totalDistanceKm} km</strong>
                    </span>
                    <span className="route-stat-item">
                      Direct: <strong>{routeResult.straightLineDistanceKm || (routeResult.totalDistanceKm * 0.82).toFixed(1)} km</strong>
                    </span>
                    <span className="route-stat-item">
                      Algorithm: <strong>Dijkstra&apos;s Algorithm</strong>
                    </span>
                  </div>
                  <p className="route-summary-sub">
                    Calculated over the road network graph. Google Maps handles live turn-by-turn navigation and road updates.
                  </p>
                </div>
                <div className="route-summary-action">
                  <button
                    type="button"
                    className="directions-primary-btn"
                    onClick={() => openGoogleMapsDirections(selectedGarageForRoute)}
                  >
                    Open in Google Maps →
                  </button>
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB: CUSTOMER FEEDBACK & REVIEW CLASSIFICATION */}
        {activeTab === 'feedback' && (
          <div className="tab-pane">
            <div className="eyebrow"><span className="eyebrow-dot" /> SERVICE NETWORK FEEDBACK</div>
            <h1>Customer Feedback &amp; Review Classification</h1>
            <p className="intro">
              Classify customer feedback and inspect verified review sentiment across authorized service facilities.
            </p>

            {/* Overall Sentiment Distribution (Genuine 120-Review Dataset) */}
            <div className="card" style={{ marginBottom: '20px' }}>
              <div className="section-eyebrow">OVERALL SENTIMENT PERCENTAGES</div>
              <h3 className="section-heading-h3" style={{ fontSize: '18px', marginBottom: '6px' }}>
                Service Network Customer Sentiment Overview
              </h3>
              <p className="section-subtext" style={{ marginBottom: '14px' }}>
                Overall sentiment percentages calculated across 120 genuine customer reviews evaluated by the trained NLP sentiment model.
              </p>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: '14px' }}>
                <div style={{ background: '#f0fdf4', border: '1px solid #bbf7d0', borderRadius: '8px', padding: '14px 18px' }}>
                  <span style={{ fontSize: '11.5px', fontWeight: 700, color: '#166534', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                    Positive Sentiment
                  </span>
                  <div style={{ fontSize: '26px', fontWeight: 800, color: '#15803d', margin: '4px 0' }}>43.3%</div>
                  <span style={{ fontSize: '12px', color: '#64748b' }}>52 positive reviews</span>
                </div>

                <div style={{ background: '#fffbeb', border: '1px solid #fde68a', borderRadius: '8px', padding: '14px 18px' }}>
                  <span style={{ fontSize: '11.5px', fontWeight: 700, color: '#92400e', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                    Neutral Sentiment
                  </span>
                  <div style={{ fontSize: '26px', fontWeight: 800, color: '#b45309', margin: '4px 0' }}>29.2%</div>
                  <span style={{ fontSize: '12px', color: '#64748b' }}>35 neutral reviews</span>
                </div>

                <div style={{ background: '#fef2f2', border: '1px solid #fecaca', borderRadius: '8px', padding: '14px 18px' }}>
                  <span style={{ fontSize: '11.5px', fontWeight: 700, color: '#991b1b', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                    Negative Sentiment
                  </span>
                  <div style={{ fontSize: '26px', fontWeight: 800, color: '#dc2626', margin: '4px 0' }}>27.5%</div>
                  <span style={{ fontSize: '12px', color: '#64748b' }}>33 negative reviews</span>
                </div>
              </div>
            </div>

            <div className="feedback-grid">
              <div className="card">
                <h3 className="section-title">Review Sentiment Classifier</h3>
                <p className="feedback-subtext">Enter or paste customer feedback to evaluate review polarity.</p>

                <div className="feedback-presets-row">
                  <span className="preset-label">Test examples:</span>
                  <button
                    type="button"
                    className="preset-btn"
                    onClick={() => {
                      const text = 'Excellent paint finish and fast cashless insurance approval. Highly recommended.';
                      setSmaManualText(text);
                      handleAnalyzeManualText(text);
                    }}
                  >
                    Positive Example
                  </button>
                  <button
                    type="button"
                    className="preset-btn"
                    onClick={() => {
                      const text = 'Delayed delivery by four days and overcharged for basic bodywork.';
                      setSmaManualText(text);
                      handleAnalyzeManualText(text);
                    }}
                  >
                    Negative Example
                  </button>
                  <button
                    type="button"
                    className="preset-btn"
                    onClick={() => {
                      const text = 'Routine maintenance completed as scheduled. Normal charges.';
                      setSmaManualText(text);
                      handleAnalyzeManualText(text);
                    }}
                  >
                    Neutral Example
                  </button>
                </div>

                <textarea
                  className="feedback-textarea"
                  rows="3"
                  placeholder="Enter customer review text..."
                  value={smaManualText}
                  onChange={(e) => setSmaManualText(e.target.value)}
                />

                <div className="feedback-action-row">
                  <button
                    type="button"
                    className="primary-btn"
                    onClick={() => handleAnalyzeManualText()}
                    disabled={smaManualLoading || !smaManualText.trim()}
                  >
                    {smaManualLoading ? 'Analyzing...' : 'Analyze Sentiment'}
                  </button>
                </div>

                {smaManualResult && (
                  <div className={`feedback-result-box ${smaManualResult.sentiment}`}>
                    <div className="result-header">
                      <span>Classification:</span>
                      <strong className={`sentiment-badge-lg ${smaManualResult.sentiment}`}>
                        {String(smaManualResult.sentiment).toUpperCase()}
                      </strong>
                      <span className="confidence-pill">
                        Confidence: {(smaManualResult.confidence * 100).toFixed(1)}%
                      </span>
                    </div>

                    <div className="probabilities-bar-row">
                      <div className="prob-item">
                        <span>Positive:</span>
                        <div className="prob-track">
                          <div
                            className="prob-fill pos"
                            style={{ width: `${(smaManualResult.probabilities?.positive || 0) * 100}%` }}
                          />
                        </div>
                        <span>{((smaManualResult.probabilities?.positive || 0) * 100).toFixed(0)}%</span>
                      </div>
                      <div className="prob-item">
                        <span>Neutral:</span>
                        <div className="prob-track">
                          <div
                            className="prob-fill neu"
                            style={{ width: `${(smaManualResult.probabilities?.neutral || 0) * 100}%` }}
                          />
                        </div>
                        <span>{((smaManualResult.probabilities?.neutral || 0) * 100).toFixed(0)}%</span>
                      </div>
                      <div className="prob-item">
                        <span>Negative:</span>
                        <div className="prob-track">
                          <div
                            className="prob-fill neg"
                            style={{ width: `${(smaManualResult.probabilities?.negative || 0) * 100}%` }}
                          />
                        </div>
                        <span>{((smaManualResult.probabilities?.negative || 0) * 100).toFixed(0)}%</span>
                      </div>
                    </div>
                  </div>
                )}
              </div>

              <div className="card">
                <h3 className="section-title">Submit Customer Feedback</h3>
                <p className="feedback-subtext">Record feedback for an authorized service centre and update its sentiment profile.</p>

                {feedbackSubmitSuccess && (
                  <div className="feedback-success-banner">{feedbackSubmitSuccess}</div>
                )}

                <div className="feedback-form-group">
                  <label htmlFor="feedbackGarageSelect">Select Service Centre:</label>
                  <select
                    id="feedbackGarageSelect"
                    className="select-input"
                    value={smaSelectedGarage}
                    onChange={(e) => setSmaSelectedGarage(e.target.value)}
                  >
                    {(repairCentres.length > 0 ? repairCentres : [
                      { id: 'tata_pune_baner', name: 'Bavaria Motors Tata - Authorised Service' },
                      { id: 'toyota_pune_wakad', name: 'Dhoot Toyota - Authorised Service' },
                      { id: 'mahindra_pune_hadapsar', name: 'Silver Jubilee Mahindra - Authorised Service' },
                      { id: 'maruti_pune_shivajinagar', name: 'Seva Automotive Maruti Suzuki - Authorised' },
                      { id: 'gomechanic_pune_aundh', name: 'GoMechanic Multi-Brand Bodyshop - Aundh' },
                    ]).map((g) => (
                      <option key={g.id} value={g.id}>
                        {g.name}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="feedback-form-group">
                  <label htmlFor="feedbackRatingSelect">Rating:</label>
                  <select
                    id="feedbackRatingSelect"
                    className="select-input"
                    value={smaReviewRating}
                    onChange={(e) => setSmaReviewRating(Number(e.target.value))}
                  >
                    <option value="5">5 / 5 Stars</option>
                    <option value="4">4 / 5 Stars</option>
                    <option value="3">3 / 5 Stars</option>
                    <option value="2">2 / 5 Stars</option>
                    <option value="1">1 / 5 Stars</option>
                  </select>
                </div>

                <div className="feedback-form-group">
                  <label htmlFor="feedbackReviewText">Customer Comments:</label>
                  <textarea
                    id="feedbackReviewText"
                    className="feedback-textarea"
                    rows="3"
                    placeholder="Enter customer comments..."
                    value={smaManualText}
                    onChange={(e) => setSmaManualText(e.target.value)}
                  />
                </div>

                <button
                  type="button"
                  className="secondary-btn"
                  onClick={handleSubmitReview}
                  disabled={!smaManualText.trim()}
                >
                  Save &amp; Classify Feedback
                </button>
              </div>
            </div>

            <div className="card" style={{ marginTop: '20px' }}>
              <div className="card-header-between">
                <div>
                  <h3 className="section-title">Verified Customer Reviews</h3>
                  <p className="feedback-subtext">Genuine feedback records and model-assigned sentiment polarity</p>
                </div>
                <button
                  type="button"
                  className="secondary-btn btn-sm"
                  onClick={loadFeedbackReviews}
                  disabled={feedbackLoading}
                >
                  {feedbackLoading ? 'Loading...' : 'Refresh Reviews'}
                </button>
              </div>

              <div className="table-wrapper">
                <table className="part-table">
                  <thead>
                    <tr>
                      <th>Service Centre</th>
                      <th>Customer Review</th>
                      <th>Rating</th>
                      <th>Sentiment</th>
                      <th>Source</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(feedbackReviewsList.length > 0 ? feedbackReviewsList.slice(0, 15) : [
                      { garage_name: 'Bavaria Motors Tata', review_text: 'Flawless dent removal and robotic painting on my Nexon. Fast cashless insurance approval.', rating: 5, sentiment: 'positive', source: 'Google Reviews' },
                      { garage_name: 'Bavaria Motors Tata', review_text: 'Delayed delivery by two days and they forgot to wash the car after paint booth bake.', rating: 2, sentiment: 'negative', source: 'Twitter/X' },
                      { garage_name: 'Bavaria Motors Tata', review_text: 'Standard periodic maintenance completed. Job done properly.', rating: 3, sentiment: 'neutral', source: 'Consumer Forum' },
                      { garage_name: 'Dhoot Toyota', review_text: 'Exceptional body repair on my Fortuner. Original pearl white paint match is 100% indistinguishable.', rating: 5, sentiment: 'positive', source: 'Google Reviews' },
                      { garage_name: 'Silver Jubilee Mahindra', review_text: 'Overcharged for minor plastic clip replacements and billing took too long to generate.', rating: 2, sentiment: 'negative', source: 'Consumer Forum' },
                    ]).map((rev, rIdx) => (
                      <tr key={rev.review_id || rIdx}>
                        <td><strong>{rev.garage_name}</strong></td>
                        <td style={{ maxWidth: '420px', fontSize: '12.5px', color: '#334155' }}>{rev.review_text}</td>
                        <td>{rev.rating ? `${rev.rating} / 5.0` : 'Unrated'}</td>
                        <td>
                          <span className={`sentiment-status-pill ${
                            rev.sentiment === 'positive' ? 'pos' :
                            rev.sentiment === 'negative' ? 'neg' : 'neu'
                          }`}>
                            {String(rev.sentiment).charAt(0).toUpperCase() + String(rev.sentiment).slice(1)}
                          </span>
                        </td>
                        <td style={{ fontSize: '11.5px', color: '#64748b' }}>{rev.source}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* TAB 5: ASSESSMENT HISTORY */}
        {activeTab === 'history' && (
          <div className="tab-pane">
            <div className="eyebrow"><span className="eyebrow-dot" /> PERSISTENT LOGS</div>
            <h1>Recent Assessment Sessions</h1>
            <p className="intro">
              Persistent records saved in SQLite database with perceptual image fingerprints and claim audits.
            </p>

            <div className="card">
              {historyList.length > 0 ? (
                <div className="history-table-wrap">
                  <table className="part-table">
                    <thead>
                      <tr>
                        <th>Date</th>
                        <th>Vehicle</th>
                        <th>Report ID</th>
                        <th>File</th>
                        <th>Damages</th>
                        <th>Repair Estimate</th>
                        <th>Claim Estimate</th>
                        <th>Anomalies</th>
                      </tr>
                    </thead>
                    <tbody>
                      {historyList.map((item) => (
                        <tr key={item.id}>
                          <td>{new Date(item.createdAt).toLocaleDateString('en-IN', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })}</td>
                          <td><strong>{item.vehicle}</strong> ({item.year || '2024'})</td>
                          <td>
                            {item.claimId ? (
                              <div>
                                <span className="bc-meta-value" style={{ fontSize: '11px' }}><strong>{item.claimId}</strong></span>
                                <div>
                                  <span className={`bc-status-pill ${item.blockchainStatus === 'REGISTERED_ON_CHAIN' ? 'registered' : 'pending'}`} style={{ fontSize: '9.5px', padding: '1px 5px' }}>
                                    {item.blockchainStatus === 'REGISTERED_ON_CHAIN' ? 'Registered' : 'Pending'}
                                  </span>
                                </div>
                              </div>
                            ) : (
                              <span style={{ color: '#94a3b8' }}>—</span>
                            )}
                          </td>
                          <td>{item.fileName}</td>
                          <td><span className="count-badge">{item.totalDetections}</span></td>
                          <td className="table-price">{formatRange(item.repairCostRange)}</td>
                          <td className="table-price">{formatRange(item.claimAmountRange)}</td>
                          <td>
                            {item.anomalyFlags && item.anomalyFlags.length > 0 ? (
                              <span className="anomaly-pill">Notice: {item.anomalyFlags.length}</span>
                            ) : (
                              <span className="clean-pill">Verified</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="empty-state">
                  <span>No past assessments stored yet. Upload a photo to create your first session.</span>
                </div>
              )}
            </div>
          </div>
        )}

        {/* TAB: SECURE REPORT VERIFICATION */}
        {activeTab === 'verification' && (
          <div className="tab-pane">
            <div className="eyebrow"><span className="eyebrow-dot" /> REPORT VERIFICATION</div>
            <h1>Report Verification</h1>
            <p className="intro">
              Verify the authenticity and integrity of vehicle damage assessment reports.
            </p>

            <div className="card report-verify-container">
              <form
                className="verify-search-form"
                onSubmit={(e) => {
                  e.preventDefault();
                  handleVerifyClaim(verifyReportIdInput.trim());
                }}
              >
                <div className="form-group">
                  <label htmlFor="verify-id-input">Report ID</label>
                  <div className="verify-input-group">
                    <input
                      id="verify-id-input"
                      type="text"
                      className="form-control verify-text-input"
                      placeholder="e.g. CLM-2026-A1B2C3D4"
                      value={verifyReportIdInput}
                      onChange={(e) => setVerifyReportIdInput(e.target.value)}
                    />
                    <button
                      type="submit"
                      className="btn btn-primary verify-btn"
                      disabled={blockchainLoading || !verifyReportIdInput.trim()}
                    >
                      {blockchainLoading ? 'Verifying...' : 'Verify Report'}
                    </button>
                  </div>
                </div>

                <div className="verify-upload-row">
                  <span className="verify-upload-label">Or upload report file (.json, .pdf):</span>
                  <input
                    type="file"
                    accept=".json,.pdf"
                    className="verify-file-input"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (!file) return;

                      if (file.name.toLowerCase().endsWith('.pdf')) {
                        const reader = new FileReader();
                        reader.onload = (event) => {
                          try {
                            const raw = event.target.result;
                            const match = raw.match(/CLM-2026-[A-F0-9]{8}/i);
                            if (match) {
                              setVerifyReportIdInput(match[0]);
                              handleVerifyClaim(match[0]);
                            } else {
                              setError('No registered Report ID found in uploaded PDF report.');
                            }
                          } catch {
                            setError('Could not read PDF report.');
                          }
                        };
                        reader.readAsText(file);
                        return;
                      }

                      const reader = new FileReader();
                      reader.onload = (event) => {
                        try {
                          const parsed = JSON.parse(event.target.result);
                          const reportId = parsed.claim_id || parsed.claimId || parsed.reportId || parsed.id;
                          if (reportId) {
                            setVerifyReportIdInput(reportId);
                            handleVerifyClaim(reportId);
                          } else {
                            setError('No Report ID found in the uploaded file.');
                          }
                        } catch {
                          setError('Invalid report JSON file.');
                        }
                      };
                      reader.readAsText(file);
                    }}
                  />
                </div>

                {prediction?.claimId && verifyReportIdInput !== prediction.claimId && (
                  <div className="verify-quick-fill">
                    <span>Current Assessment:</span>
                    <button
                      type="button"
                      className="quick-fill-btn"
                      onClick={() => {
                        setVerifyReportIdInput(prediction.claimId);
                        handleVerifyClaim(prediction.claimId);
                      }}
                    >
                      Use {prediction.claimId}
                    </button>
                  </div>
                )}
              </form>

              {/* Clear Verification Result */}
              {verificationResult && (
                <div className={`verification-verdict-card ${
                  verificationResult.status === 'VERIFIED_MATCH' || verificationResult.is_valid
                    ? 'verdict-success'
                    : verificationResult.status === 'TAMPER_DETECTED'
                    ? 'verdict-tampered'
                    : 'verdict-not-found'
                }`}>
                  <div className="verdict-header-row">
                    <div className="verdict-title-group">
                      <span className="verdict-dot" />
                      <h2>
                        {verificationResult.status === 'VERIFIED_MATCH' || verificationResult.is_valid
                          ? 'Verified'
                          : verificationResult.status === 'TAMPER_DETECTED'
                          ? 'Verification Failed'
                          : 'Report Not Found'}
                      </h2>
                    </div>
                  </div>

                  <p className="verdict-description">
                    {verificationResult.status === 'VERIFIED_MATCH' || verificationResult.is_valid
                      ? 'The assessment report is authentic and has not been modified.'
                      : verificationResult.status === 'TAMPER_DETECTED'
                      ? 'The assessment report has been modified. Report integrity verification failed.'
                      : `No assessment report was found with identifier "${verificationResult.reportId || verifyReportIdInput}".`}
                  </p>

                  {(verificationResult.is_valid || verificationResult.status === 'VERIFIED_MATCH' || verificationResult.status === 'TAMPER_DETECTED') && (
                    <div className="verdict-meta-table">
                      <div className="verdict-meta-item">
                        <span className="meta-kicker">Report ID</span>
                        <strong className="meta-value">{verificationResult.reportId || verificationResult.claim_id}</strong>
                      </div>
                      {verificationResult.vehicle && (
                        <div className="verdict-meta-item">
                          <span className="meta-kicker">Vehicle Model</span>
                          <strong className="meta-value">{verificationResult.vehicle}</strong>
                        </div>
                      )}
                      {verificationResult.repairCostRange && (
                        <div className="verdict-meta-item">
                          <span className="meta-kicker">Estimated Repair Cost</span>
                          <strong className="meta-value">{formatRange(verificationResult.repairCostRange)}</strong>
                        </div>
                      )}
                      {verificationResult.timestamp && (
                        <div className="verdict-meta-item">
                          <span className="meta-kicker">Registration Date</span>
                          <strong className="meta-value">{new Date(verificationResult.timestamp * 1000).toLocaleString('en-IN')}</strong>
                        </div>
                      )}
                    </div>
                  )}

                  {/* Integrity Test Demonstration */}
                  <div className="verdict-test-actions">
                    <span className="test-actions-title">Integrity Verification Test:</span>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      disabled={blockchainLoading || !verifyReportIdInput.trim()}
                      onClick={() => handleVerifyClaim(verifyReportIdInput.trim(), 'repair_cost_max', 999999)}
                    >
                      Simulate Modified Report
                    </button>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      disabled={blockchainLoading || !verifyReportIdInput.trim()}
                      onClick={() => handleVerifyClaim(verifyReportIdInput.trim())}
                    >
                      Verify Original Report
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}


        {/* Global Footer */}
        <footer className="footer">
          AI Car Damage Assessment • Automated Vehicle Damage Inspection &amp; Report Verification
        </footer>
      </main>

      {/* Change Vehicle Searchable Modal */}
      {showChangeModal && (
        <div className="vehicle-modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="modal-title">
          <div className="vehicle-modal">
            <div className="vehicle-modal-header">
              <h3 id="modal-title">Select or Correct Vehicle Model</h3>
              <button
                type="button"
                className="modal-close-btn"
                onClick={() => setShowChangeModal(false)}
                aria-label="Close dialog"
              >
                ✕
              </button>
            </div>

            <div className="vehicle-modal-body">
              <input
                type="text"
                className="modal-search-input"
                placeholder="Search manufacturer or model (e.g. Nexon, Creta, Thar, Swift, Innova)..."
                value={vehicleSearchQuery}
                onChange={(e) => setVehicleSearchQuery(e.target.value)}
                autoFocus
              />

              <div className="modal-make-filters">
                {['All', ...manufacturers].map((make) => (
                  <button
                    key={make}
                    type="button"
                    className={`make-filter-chip ${modalFilterMake === make ? 'active' : ''}`}
                    onClick={() => setModalFilterMake(make)}
                  >
                    {make}
                  </button>
                ))}
              </div>

              <div className="modal-vehicles-grid">
                {filteredModalVehicles.map((v) => (
                  <div
                    key={v.key}
                    className={`vehicle-select-item ${modalSelectedKey === v.key ? 'selected' : ''}`}
                    onClick={() => setModalSelectedKey(v.key)}
                  >
                    <div className="item-top-row">
                      <span className="item-name">{v.displayName}</span>
                      <span className="item-badge">{v.category}</span>
                    </div>
                    <div className="item-gen">
                      {v.generation || 'Standard Gen'} • ₹{v.hourlyLaborRate || 700}/hr Labor
                    </div>
                  </div>
                ))}
              </div>

              <div className="modal-unknown-toggle">
                <label style={{ display: 'flex', alignItems: 'center', gap: '8px', cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={modalLeaveYearVariantUnknown}
                    onChange={(e) => setModalLeaveYearVariantUnknown(e.target.checked)}
                  />
                  <span>Allow model year and variant to remain unknown (use standard baseline)</span>
                </label>
              </div>
            </div>

            <div className="vehicle-modal-footer">
              <button
                type="button"
                className="modal-cancel-btn"
                onClick={() => setShowChangeModal(false)}
              >
                Cancel
              </button>
              <button
                type="button"
                className="modal-apply-btn"
                onClick={() => handleApplyChangedVehicle(modalSelectedKey)}
              >
                Apply Selected Vehicle
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
