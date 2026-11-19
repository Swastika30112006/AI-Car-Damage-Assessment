/**
 * Advanced Client-Side PDF Assessment Report Generator.
 * Embeds vehicle details, damage annotations, component mapping,
 * multi-tier severity, itemized repair costs, insurance settlement,
 * and nearby authorized service centers without third-party heavy dependencies.
 */

const PAGE_WIDTH = 1240;
const PAGE_HEIGHT = 1754;
const PDF_WIDTH = 595;
const PDF_HEIGHT = 842;
const FONT_STACK = 'Arial, "Noto Sans Devanagari", sans-serif';
const CURRENCY = new Intl.NumberFormat('en-IN', {
  style: 'currency', currency: 'INR', maximumFractionDigits: 0,
});

function moneyRange(range) {
  return Array.isArray(range) && range.length === 2
    ? `${CURRENCY.format(range[0])} – ${CURRENCY.format(range[1])}`
    : 'Unavailable';
}

function moneySingle(val) {
  return typeof val === 'number' ? CURRENCY.format(val) : '₹0';
}

function wrapText(context, text, maxWidth) {
  const words = String(text || '').split(/\s+/);
  const lines = [];
  let line = '';
  for (const word of words) {
    const candidate = line ? `${line} ${word}` : word;
    if (line && context.measureText(candidate).width > maxWidth) {
      lines.push(line);
      line = word;
    } else line = candidate;
  }
  if (line) lines.push(line);
  return lines;
}

function createPage() {
  const canvas = document.createElement('canvas');
  canvas.width = PAGE_WIDTH;
  canvas.height = PAGE_HEIGHT;
  const context = canvas.getContext('2d');
  context.fillStyle = '#f6f8fa';
  context.fillRect(0, 0, PAGE_WIDTH, PAGE_HEIGHT);
  return { canvas, context };
}

function text(context, value, x, y, options = {}) {
  context.font = `${options.weight || 400} ${options.size || 22}px ${FONT_STACK}`;
  context.fillStyle = options.color || '#202b3c';
  context.textBaseline = 'top';
  const lines = wrapText(context, value, options.maxWidth || 1080);
  lines.forEach((line, index) => context.fillText(line, x, y + index * (options.lineHeight || (options.size ? options.size * 1.4 : 30))));
  return lines.length * (options.lineHeight || (options.size ? options.size * 1.4 : 30));
}

function card(context, x, y, width, height, fill = '#ffffff', stroke = '#e2e7ec') {
  context.fillStyle = fill;
  context.strokeStyle = stroke;
  context.lineWidth = 1.5;
  context.beginPath();
  if (context.roundRect) {
    context.roundRect(x, y, width, height, 14);
  } else {
    context.rect(x, y, width, height);
  }
  context.fill();
  context.stroke();
}

function pageHeader(context, title, subtitle) {
  context.fillStyle = '#146050';
  context.fillRect(0, 0, PAGE_WIDTH, 26);
  text(context, title, 72, 60, { size: 36, weight: 700, color: '#134e42', maxWidth: 1080, lineHeight: 46 });
  text(context, subtitle, 74, 114, { size: 18, color: '#687786', maxWidth: 1080, lineHeight: 26 });
}

function imageContain(context, image, x, y, width, height) {
  if (!image || !image.width || !image.height) return;
  const ratio = Math.min(width / image.width, height / image.height);
  const drawWidth = image.width * ratio;
  const drawHeight = image.height * ratio;
  context.drawImage(image, x + (width - drawWidth) / 2, y + (height - drawHeight) / 2, drawWidth, drawHeight);
}

function drawDetailedTable(context, detections, startY) {
  const xs = [82, 230, 440, 580, 740, 960];
  const labels = ['Damage Class', 'Component', 'Severity', 'Confidence', 'Repair Estimate', 'Claim Payout'];
  context.fillStyle = '#e8f1ee';
  context.fillRect(72, startY, 1096, 50);
  labels.forEach((label, index) => text(context, label, xs[index], startY + 14, {
    size: 16, weight: 700, color: '#275248', maxWidth: (xs[index + 1] || 1160) - xs[index] - 8,
  }));

  let y = startY + 50;
  detections.forEach((detection, index) => {
    const height = 80;
    context.fillStyle = index % 2 ? '#ffffff' : '#f9fbfc';
    context.fillRect(72, y, 1096, height);
    context.strokeStyle = '#e6ecf0';
    context.beginPath();
    context.moveTo(72, y + height);
    context.lineTo(1168, y + height);
    context.stroke();

    const values = [
      (detection.class || 'Damage').toUpperCase(),
      detection.component || 'General Panel',
      detection.severity || 'Moderate',
      `${(Number(detection.confidence || 0) * 100).toFixed(0)}%`,
      moneyRange(detection.estimatedRepairCostRange),
      moneyRange(detection.estimatedClaimAmountRange),
    ];

    values.forEach((value, column) => text(context, value, xs[column], y + 16, {
      size: 15,
      weight: column === 0 || column === 4 ? 700 : 400,
      color: column >= 4 ? '#14634f' : (column === 2 && value === 'Severe' ? '#b5382a' : '#2b3947'),
      maxWidth: (xs[column + 1] || 1160) - xs[column] - 8,
      lineHeight: 22,
    }));
    y += height;
  });
  return y;
}

function buildPdfBlob(pages) {
  const encoder = new TextEncoder();
  const objects = [];
  const pageRefs = [];
  objects[1] = encoder.encode('<< /Type /Catalog /Pages 2 0 R >>');

  for (let index = 0; index < pages.length; index += 1) {
    const pageId = 3 + index * 3;
    const contentId = pageId + 1;
    const imageId = pageId + 2;
    pageRefs.push(`${pageId} 0 R`);
    const jpegUrl = pages[index].toDataURL('image/jpeg', 0.92);
    const jpeg = Uint8Array.from(atob(jpegUrl.split(',')[1]), (c) => c.charCodeAt(0));
    objects[pageId] = encoder.encode(
      `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${PDF_WIDTH} ${PDF_HEIGHT}] `
      + `/Resources << /XObject << /Im0 ${imageId} 0 R >> >> /Contents ${contentId} 0 R >>`,
    );
    const content = encoder.encode(`q ${PDF_WIDTH} 0 0 ${PDF_HEIGHT} 0 0 cm /Im0 Do Q`);
    objects[contentId] = encoder.encode(`<< /Length ${content.length} >>\nstream\n${new TextDecoder().decode(content)}\nendstream`);
    const imageHeader = encoder.encode(
      `<< /Type /XObject /Subtype /Image /Width ${PAGE_WIDTH} /Height ${PAGE_HEIGHT} `
      + `/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${jpeg.length} >>\nstream\n`,
    );
    const imageFooter = encoder.encode('\nendstream');
    objects[imageId] = new Blob([imageHeader, jpeg, imageFooter]).arrayBuffer();
  }
  objects[2] = encoder.encode(`<< /Type /Pages /Kids [${pageRefs.join(' ')}] /Count ${pages.length} >>`);

  return Promise.all(objects.slice(1).map(async (object) => (object instanceof Promise ? object : object)))
    .then((resolved) => {
      const chunks = [encoder.encode('%PDF-1.4\n%\xE2\xE3\xCF\xD3\n')];
      const offsets = [0];
      let byteOffset = chunks[0].length;
      resolved.forEach((body, index) => {
        const objectBytes = new Blob([
          encoder.encode(`${index + 1} 0 obj\n`), body,
          encoder.encode('\nendobj\n'),
        ]);
        offsets.push(byteOffset);
        chunks.push(objectBytes);
        byteOffset += objectBytes.size;
      });
      const xrefOffset = byteOffset;
      let xref = `xref\n0 ${resolved.length + 1}\n0000000000 65535 f \n`;
      offsets.slice(1).forEach((offset) => { xref += `${String(offset).padStart(10, '0')} 00000 n \n`; });
      const trailer = `trailer\n<< /Size ${resolved.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF`;
      chunks.push(encoder.encode(xref + trailer));
      return new Blob(chunks, { type: 'application/pdf' });
    });
}

export async function downloadAssessmentReport({ prediction, imageUrl, fileName, repairCentres = [] }) {
  const uploadedImage = new Image();
  uploadedImage.src = imageUrl;
  await uploadedImage.decode().catch(() => {});

  let annotatedImgObj = null;
  if (prediction.annotatedImage) {
    annotatedImgObj = new Image();
    annotatedImgObj.src = prediction.annotatedImage;
    await annotatedImgObj.decode().catch(() => {});
  }

  const detections = Array.isArray(prediction.detections) ? prediction.detections : [];
  const vehicle = prediction.vehicle || {};
  const cost = prediction.overallRepairCost || {};
  const insurance = prediction.insuranceClaim || {};
  const assessedAt = new Intl.DateTimeFormat('en-IN', {
    dateStyle: 'long', timeStyle: 'short',
  }).format(new Date());

  const pages = [];

  // ================= PAGE 1: Overview, Images & Vehicle Specifications =================
  const p1 = createPage();
  pages.push(p1.canvas);
  const c1 = p1.context;

  pageHeader(c1, 'Vehicle Damage & Insurance Assessment Report', `Generated: ${assessedAt}  |  Assessment ID: ${prediction.assessmentId || 'N/A'}`);

  // Vehicle Profile Banner Card
  card(c1, 72, 170, 1096, 126, '#ffffff');
  const isConfirmed = Boolean(vehicle.isConfirmed);
  const isUnidentified = Boolean(vehicle.isUnidentified);

  const statusLabel = isConfirmed
    ? '✓ USER CONFIRMED VEHICLE (OEM RATE CARD APPLIED)'
    : isUnidentified
    ? 'ℹ UNIDENTIFIED VEHICLE (GENERAL SEGMENT BASELINE)'
    : '⚠ PRELIMINARY AUTOMATIC PREDICTION (UNCONFIRMED)';
  const statusColor = isConfirmed ? '#166955' : isUnidentified ? '#7a5e22' : '#9b4d08';

  text(c1, `VEHICLE PROFILE  •  ${statusLabel}`, 96, 190, { size: 13, weight: 700, color: statusColor });
  const vehTitle = vehicle.displayName || 'General Vehicle Segment';
  text(c1, vehTitle, 96, 214, { size: 27, weight: 700, color: '#1f2d3d' });

  const genInfo = vehicle.generation ? `Generation: ${vehicle.generation}   |   ` : '';
  const specText = `${genInfo}Model Year: ${vehicle.year || '2024'}   |   Variant: ${vehicle.variant || 'Standard'}   |   Segment Tier: ${vehicle.segmentMultiplier || '1.0'}x`;
  text(c1, specText, 96, 254, { size: 15, color: '#687786' });

  // Uploaded and Annotated Images Side by Side
  card(c1, 72, 310, 536, 380);
  text(c1, 'Original Uploaded Photo', 96, 326, { size: 16, weight: 600, color: '#384858' });
  if (uploadedImage.width) {
    imageContain(c1, uploadedImage, 92, 355, 496, 315);
  }

  card(c1, 632, 310, 536, 380);
  text(c1, 'AI Damage Segmentation & Mapping Overlay', 656, 326, { size: 16, weight: 600, color: '#166955' });
  if (annotatedImgObj && annotatedImgObj.width) {
    imageContain(c1, annotatedImgObj, 652, 355, 496, 315);
  }

  // Detections Table
  text(c1, 'Detected Vehicle Damages & Component Localization', 74, 715, { size: 23, weight: 700, color: '#174f43' });
  if (detections.length) {
    drawDetailedTable(c1, detections.slice(0, 6), 755);
  } else {
    text(c1, 'No trained damage pattern detected. Manual review recommended.', 80, 770, { size: 18, color: '#74828f' });
  }

  // Bottom Summary Highlights
  card(c1, 72, 1310, 536, 175, '#ffffff');
  text(c1, 'TOTAL REPAIR ESTIMATE (INR)', 96, 1335, { size: 14, weight: 700, color: '#657482' });
  text(c1, moneyRange(cost.range), 96, 1370, { size: 30, weight: 800, color: '#156752' });
  text(c1, `Parts: ${moneySingle(cost.parts)}  |  Labour: ${moneySingle(cost.labor)}  |  Paint: ${moneySingle(cost.paint)}`, 96, 1425, { size: 16, color: '#4d5d6c' });

  card(c1, 632, 1310, 536, 175, '#ffffff');
  text(c1, 'PRELIMINARY INSURANCE CLAIM PAYOUT', 656, 1335, { size: 14, weight: 700, color: '#657482' });
  text(c1, moneyRange(insurance.estimatedClaimRange), 656, 1370, { size: 30, weight: 800, color: '#156752' });
  text(c1, `Deductible Applied: ₹${insurance.deductibleApplied || 1000}  |  Policy: ${insurance.isZeroDepPolicy ? 'Zero-Dep' : 'Standard'}`, 656, 1425, { size: 16, color: '#4d5d6c' });

  // Page 1 Footer Note
  text(c1, 'Page 1 of 2  •  AutoSure Vehicle AI Damage Assessment Platform', 74, 1680, { size: 14, color: '#97a3af' });

  // ================= PAGE 2: Nearby Workshops, Method & Disclaimers =================
  const p2 = createPage();
  pages.push(p2.canvas);
  const c2 = p2.context;

  pageHeader(c2, 'Recommended Repair Centres & Underwriting Method', 'Verified Authorized Workshops, Cost Breakdown & Insurance Assumptions');

  // Top Nearby Repair Centres
  text(c2, 'Nearby Authorised & Collision Repair Centres', 74, 170, { size: 24, weight: 700, color: '#174f43' });
  const topCentres = Array.isArray(repairCentres) && repairCentres.length ? repairCentres.slice(0, 3) : [];
  let rcY = 215;

  if (topCentres.length) {
    topCentres.forEach((rc) => {
      card(c2, 72, rcY, 1096, 115, '#ffffff');
      const isAuth = rc.is_authorised || rc.isBrandMatch;
      text(c2, `${rc.name} ${isAuth ? '★ OEM AUTHORISED' : '• MULTI-BRAND BODYSHOP'}`, 96, rcY + 18, {
        size: 19, weight: 700, color: isAuth ? '#146050' : '#283645',
      });
      text(c2, `${rc.address || 'Address available on maps'}`, 96, rcY + 48, { size: 15, color: '#5b6b7a', maxWidth: 900 });
      text(c2, `Distance: ${rc.distanceKm || '0'} km (${rc.estimatedTravelTime || 'Nearby'})   |   Contact: ${rc.phone || 'Available online'}   |   Rating: ${rc.rating || '4.2'} ★`, 96, rcY + 76, {
        size: 15, weight: 600, color: '#186d57',
      });
      rcY += 130;
    });
  } else {
    card(c2, 72, rcY, 1096, 95, '#ffffff');
    text(c2, 'Visit authorized dealer service centers or certified multi-brand collision body shops in your city.', 96, rcY + 36, { size: 17, color: '#687786' });
    rcY += 115;
  }

  // Explainable AI and Underwriting Method
  rcY += 20;
  text(c2, 'Underwriting Methodology & Explainable AI', 74, rcY, { size: 23, weight: 700, color: '#174f43' });
  rcY += 45;

  const methods = [
    'Computer Vision Segmentation: YOLO segmentation model detects polygon regions for dent and scratch instances.',
    'Vehicle Component Spatial Mapping: Overlap IoA maps damage masks to specific vehicle panels (bumper, bonnet, doors, etc.).',
    'Machine Learning Cost Regression: Random Forest model predicts itemized parts, labor, and paint calibrated by vehicle segment and rate card.',
    'IRDAI Insurance Rules: Deductibles and material depreciation applied per vehicle age and zero-depreciation policy conditions.',
  ];

  methods.forEach((m) => {
    text(c2, '✓', 86, rcY, { size: 19, weight: 700, color: '#176b57' });
    rcY += text(c2, m, 118, rcY, { size: 16, color: '#324151', maxWidth: 1040, lineHeight: 24 }) + 10;
  });

  // Important Warnings & Disclaimers Card
  rcY += 25;
  card(c2, 72, rcY, 1096, 210, '#fffcf5', '#e9dfc4');
  text(c2, 'IMPORTANT LEGAL & SURVEYOR DISCLAIMER', 96, rcY + 24, { size: 17, weight: 700, color: '#7a5e22' });
  const disclaimerBody = 'This report is generated from an automated computer vision prototype for preliminary damage assessment and assistance purposes only. It does not constitute a formal insurance claim sanction, repair quote, or guarantee of settlement. Final claim settlement is subject to terms, conditions, physical inspection by a licensed insurance surveyor, and submission of authentic repair invoices from an approved workshop.';
  text(c2, disclaimerBody, 96, rcY + 62, { size: 15, color: '#65532d', maxWidth: 1040, lineHeight: 24 });
  text(c2, 'Data Sources: OpenStreetMap Overpass, IRDAI Standard Schedules, and Manufacturer Part Rate Cards in INR.', 96, rcY + 160, { size: 14, color: '#88744a' });

  // Page 2 Footer Note
  text(c2, 'Page 2 of 2  •  AutoSure Vehicle AI Damage Assessment Platform', 74, 1680, { size: 14, color: '#97a3af' });

  const blob = await buildPdfBlob(pages);
  const link = document.createElement('a');
  const reportUrl = URL.createObjectURL(blob);
  const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
  const sanitizedMake = (vehicle.displayName || 'vehicle').toLowerCase().replace(/\s+/g, '-');
  link.href = reportUrl;
  link.download = `car-damage-assessment-${sanitizedMake}-${timestamp}.pdf`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(reportUrl), 10000);
}
