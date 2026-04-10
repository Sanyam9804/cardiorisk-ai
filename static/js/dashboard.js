/**
 * CardioRisk AI — Clinical Dashboard Controller
 * Handles: form validation, API calls, gauge animation, SHAP rendering
 */

'use strict';

// ── Configuration ─────────────────────────────────────────────
const API_BASE = window.location.origin;
const PREDICT_ENDPOINT = `${API_BASE}/api/v1/predict`;
const HEALTH_ENDPOINT  = `${API_BASE}/api/v1/health`;

// ── Arc geometry (matches SVG viewBox) ───────────────────────
const ARC_TOTAL = 251;   // Approximate arc length for the 180° gauge path

// ── DOM refs ─────────────────────────────────────────────────
const form          = document.getElementById('patient-form');
const btnPredict    = document.getElementById('btn-predict');
const btnDemo       = document.getElementById('btn-demo');
const btnNew        = document.getElementById('btn-new');
const btnCopy       = document.getElementById('btn-copy');
const formError     = document.getElementById('form-error');
const emptyState    = document.getElementById('empty-state');
const loadingState  = document.getElementById('loading-state');
const resultsPanel  = document.getElementById('results-panel');
const gaugeArc      = document.getElementById('gauge-arc');
const gaugeNeedle   = document.getElementById('gauge-needle');
const gaugeScore    = document.getElementById('gauge-score');
const riskBanner    = document.getElementById('risk-banner');
const riskLabelText = document.getElementById('risk-label-text');
const riskConfidence= document.getElementById('risk-confidence');
const shapBars      = document.getElementById('shap-bars');
const disclaimerText= document.getElementById('disclaimer-text');

// ── High-risk demo patient (reference case from clinical spec) ─
const DEMO_PATIENT = {
  age: 63, sex: 1, cp: 3, trestbps: 145, chol: 233, fbs: 1,
  restecg: 0, thalach: 150, exang: 0, oldpeak: 2.3,
  slope: 0, ca: 0, thal: 1,
};

// ── Feature display names ─────────────────────────────────────
const FEATURE_LABELS = {
  age:          'Age',
  sex:          'Sex',
  cp:           'Chest Pain Type',
  trestbps:     'Resting BP',
  chol:         'Cholesterol',
  fbs:          'Fasting Blood Sugar',
  restecg:      'Resting ECG',
  thalach:      'Max Heart Rate',
  exang:        'Exercise Angina',
  oldpeak:      'ST Depression',
  slope:        'ST Slope',
  ca:           'Major Vessels',
  thal:         'Thalassemia',
  age_band:     'Age Band',
  high_chol:    'High Cholesterol',
  hypertension: 'Hypertension',
  tachycardia:  'Tachycardia',
  st_severe:    'Severe ST ∆',
  composite_risk:'Composite Risk',
};

// ═════════════════════════════════════════════════════════════
//  Form helpers
// ═════════════════════════════════════════════════════════════

function fillForm(patient) {
  Object.entries(patient).forEach(([key, val]) => {
    const el = document.getElementById(key);
    if (el) el.value = val;
  });
  clearValidationStyles();
}

function readForm() {
  const data = {};
  const fields = ['age','sex','cp','trestbps','chol','fbs','restecg',
                  'thalach','exang','oldpeak','slope','ca','thal'];
  fields.forEach(f => {
    const el = document.getElementById(f);
    const val = el.value;
    if (val === '' || val === null) throw new Error(`Field "${f}" is required`);
    data[f] = f === 'oldpeak' ? parseFloat(val) : parseInt(val, 10);
  });
  return data;
}

function validateForm() {
  let valid = true;
  const fields = ['age','sex','cp','trestbps','chol','fbs','restecg',
                  'thalach','exang','oldpeak','slope','ca','thal'];
  fields.forEach(f => {
    const el = document.getElementById(f);
    if (!el.value.toString().trim()) {
      el.classList.add('invalid');
      valid = false;
    } else {
      el.classList.remove('invalid');
    }
  });
  return valid;
}

function clearValidationStyles() {
  document.querySelectorAll('.invalid').forEach(el => el.classList.remove('invalid'));
}

function showError(msg) {
  formError.textContent = msg;
  formError.hidden = false;
}
function hideError() {
  formError.hidden = true;
}


// ═════════════════════════════════════════════════════════════
//  UI state machine
// ═════════════════════════════════════════════════════════════

function showEmpty() {
  emptyState.hidden   = false;
  loadingState.hidden = true;
  resultsPanel.hidden = true;
}
function showLoading() {
  emptyState.hidden   = true;
  loadingState.hidden = false;
  resultsPanel.hidden = true;
}
function showResults() {
  emptyState.hidden   = true;
  loadingState.hidden = true;
  resultsPanel.hidden = false;
  resultsPanel.classList.add('animate-in');
}


// ═════════════════════════════════════════════════════════════
//  Gauge animation
// ═════════════════════════════════════════════════════════════

/**
 * Animate the SVG arc gauge to represent a risk score [0,1].
 * Arc starts at the 9-o'clock position and sweeps clockwise.
 */
function animateGauge(score) {
  // dashoffset: ARC_TOTAL = fully hidden, 0 = fully shown
  const offset = ARC_TOTAL - (score * ARC_TOTAL);

  // Colour: green < 0.40, amber 0.40–0.65, red > 0.65
  let arcColor, riskClass, bannerIcon;
  if (score < 0.40) {
    arcColor = '#22c55e'; riskClass = 'risk-low'; bannerIcon = '🟢';
  } else if (score < 0.65) {
    arcColor = '#f59e0b'; riskClass = 'risk-medium'; bannerIcon = '🟡';
  } else {
    arcColor = '#f43f5e'; riskClass = 'risk-high'; bannerIcon = '🔴';
  }

  // Animate arc
  gaugeArc.style.stroke = arcColor;
  gaugeArc.style.strokeDashoffset = offset;

  // Move needle along the arc path (180° sweep from left to right)
  const angle = score * Math.PI; // 0 → π
  const cx = 100 + 80 * Math.cos(Math.PI - angle);
  const cy = 100 - 80 * Math.sin(Math.PI - angle);
  gaugeNeedle.setAttribute('cx', cx.toFixed(1));
  gaugeNeedle.setAttribute('cy', cy.toFixed(1));
  gaugeNeedle.style.fill = arcColor;

  // Score text
  gaugeScore.textContent = (score * 100).toFixed(1) + '%';

  // Risk banner
  riskBanner.className = `risk-banner ${riskClass}`;
  return { arcColor, riskClass, bannerIcon };
}


// ═════════════════════════════════════════════════════════════
//  SHAP bar rendering
// ═════════════════════════════════════════════════════════════

function renderShapBars(reasons) {
  shapBars.innerHTML = '';
  if (!reasons || reasons.length === 0) {
    shapBars.innerHTML = '<p style="color:var(--text-muted);font-size:.8rem">No SHAP data available.</p>';
    return;
  }

  const maxImpact = Math.max(...reasons.map(r => r.impact));

  reasons.forEach((r, i) => {
    const pct = maxImpact > 0 ? (r.impact / maxImpact) * 100 : 0;
    const isIncrease = r.direction === 'increases_risk';
    const label = FEATURE_LABELS[r.feature] || r.feature;
    const sign = isIncrease ? '+' : '−';
    const cls  = isIncrease ? 'increases' : 'decreases';

    const row = document.createElement('div');
    row.className = 'shap-row';
    row.setAttribute('role', 'listitem');
    row.setAttribute('aria-label', `${label}: ${sign}${r.impact.toFixed(3)} SHAP impact`);

    row.innerHTML = `
      <span class="shap-feature" title="${label}">${label}</span>
      <div class="shap-track" aria-hidden="true">
        <div class="shap-fill ${cls}" style="width:0%" data-target="${pct.toFixed(1)}%"></div>
      </div>
      <span class="shap-value ${cls}">${sign}${r.impact.toFixed(3)}</span>
    `;

    shapBars.appendChild(row);

    // Staggered bar animation
    setTimeout(() => {
      const fill = row.querySelector('.shap-fill');
      fill.style.width = fill.dataset.target;
    }, 80 + i * 120);
  });
}


// ═════════════════════════════════════════════════════════════
//  Prediction API call
// ═════════════════════════════════════════════════════════════

async function runPrediction(patientData) {
  showLoading();
  hideError();
  btnPredict.disabled = true;

  try {
    const response = await fetch(PREDICT_ENDPOINT, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patientData),
      signal: AbortSignal.timeout(15_000),
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || `Server error: ${response.status}`);
    }

    const result = await response.json();
    renderResult(result);
  } catch (err) {
    showEmpty();
    showError(
      err.name === 'TimeoutError'
        ? 'Request timed out. Is the API server running?'
        : `Prediction failed: ${err.message}`
    );
  } finally {
    btnPredict.disabled = false;
  }
}


// ═════════════════════════════════════════════════════════════
//  Render result
// ═════════════════════════════════════════════════════════════

function renderResult(result) {
  const score = result.risk_score;
  const { riskClass, bannerIcon } = animateGauge(score);

  // Risk banner
  const labelMap = { HIGH: '⚠ HIGH RISK', LOW: '✓ LOW RISK' };
  riskLabelText.textContent = labelMap[result.risk_label] || result.risk_label;
  riskConfidence.textContent = `Model confidence: ${result.confidence}`;

  // Banner icon
  const iconEl = riskBanner.querySelector('.risk-banner-icon');
  if (iconEl) iconEl.textContent = bannerIcon;

  // SHAP explanations
  renderShapBars(result.top_reasons || []);

  // Disclaimer
  if (result.disclaimer) disclaimerText.textContent = result.disclaimer;

  // Store for copy-to-clipboard
  form._lastResult = result;

  showResults();
}


// ═════════════════════════════════════════════════════════════
//  Event listeners
// ═════════════════════════════════════════════════════════════

// Submit form
form.addEventListener('submit', async (e) => {
  e.preventDefault();
  hideError();

  if (!validateForm()) {
    showError('Please fill in all required fields before assessing risk.');
    return;
  }

  try {
    const patientData = readForm();
    await runPrediction(patientData);
  } catch (err) {
    showError(err.message);
    showEmpty();
  }
});

// Demo patient
btnDemo.addEventListener('click', () => {
  fillForm(DEMO_PATIENT);
  hideError();
});

// New assessment
btnNew.addEventListener('click', () => {
  form.reset();
  clearValidationStyles();
  hideError();
  showEmpty();
});

// Copy report
btnCopy.addEventListener('click', () => {
  const result = form._lastResult;
  if (!result) return;

  const reasons = (result.top_reasons || [])
    .map(r => `  • ${FEATURE_LABELS[r.feature] || r.feature}: ${r.direction === 'increases_risk' ? '+' : '−'}${r.impact.toFixed(3)}`)
    .join('\n');

  const report = [
    '=== CardioRisk AI — Assessment Report ===',
    `Risk Score   : ${(result.risk_score * 100).toFixed(1)}%`,
    `Risk Label   : ${result.risk_label}`,
    `Confidence   : ${result.confidence}`,
    '',
    'Top SHAP Drivers:',
    reasons,
    '',
    result.disclaimer || '',
    `Generated    : ${new Date().toISOString()}`,
  ].join('\n');

  navigator.clipboard.writeText(report).then(() => {
    btnCopy.textContent = '✓ Copied!';
    setTimeout(() => { btnCopy.textContent = 'Copy Report'; }, 2000);
  });
});

// Remove invalid highlight on user input
document.querySelectorAll('input, select').forEach(el => {
  el.addEventListener('input', () => el.classList.remove('invalid'));
  el.addEventListener('change', () => el.classList.remove('invalid'));
});

// ── Initial state ─────────────────────────────────────────────
showEmpty();
