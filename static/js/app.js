/* ==========================================================================
   Can I borrow.ai — application script

   Structural changes from the previous version:

   * Nothing is scored on page load. The old build ran an evaluation against
     default form values before the user had done anything, so the interface
     opened on a verdict nobody had asked for and had no empty state.
   * `alert()` is gone. Validation failures now render inline, next to the
     control that caused them, which is where the user is looking.
   * Tabs are a real ARIA tablist with arrow-key navigation.
   * The what-if view plots the model's full response curve rather than a
     single number, which is what makes it a sensitivity tool.
   ========================================================================== */

(() => {
'use strict';

/* --------------------------------------------------------------- 1. State */

const state = {
    model: null,
    models: [],
    modelInfo: null,
    lastResult: null,
    baseline: null,        // what-if reference point
    baseRate: null,        // portfolio default rate, for chart reference lines
    batch: [],
    batchMeta: null,
    filter: 'all',
    query: '',
    sort: { key: 'default_prob', dir: 'desc' },
    curveField: 'CreditScore',
};

const charts = { importance: null, sensitivity: null };

const REDUCED_MOTION = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const IS_MAC = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);

const TIER_COLOR = {
    'Low Risk':      'var(--success)',
    'Moderate Risk': 'var(--warning)',
    'Elevated Risk': 'var(--caution)',
    'Critical Risk': 'var(--danger)',
};
const TIER_BADGE = {
    'Low Risk': 'badge-success',
    'Moderate Risk': 'badge-warning',
    'Elevated Risk': 'badge-caution',
    'Critical Risk': 'badge-danger',
};

/* ------------------------------------------------------------- 2. Helpers */

const $  = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const money = (n, digits = 0) => (Number(n) < 0 ? '-₦' : '₦') + Math.abs(Number(n)).toLocaleString('en-NG', {
    minimumFractionDigits: digits, maximumFractionDigits: digits,
});
/* Compact Naira for chart labels, where ₦12,500,000 would not fit: ₦12.5M. */
const moneyShort = n => '₦' + Number(n).toLocaleString('en-NG', {
    notation: 'compact', maximumFractionDigits: 1,
});
const pct = (n, digits = 1) => `${Number(n).toFixed(digits)}%`;

function debounce(fn, ms) {
    let t;
    return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

/** Single fetch wrapper so every call site handles structured errors the same way. */
async function api(path, options = {}) {
    const response = await fetch(path, options);
    let body = null;
    try { body = await response.json(); } catch { /* non-JSON error page */ }

    if (!response.ok || (body && body.status === 'error')) {
        const err = (body && body.error) || {};
        const problem = new Error(err.message || `Request failed (${response.status})`);
        problem.code = err.code || 'http_error';
        problem.details = Array.isArray(err.details) ? err.details : null;
        problem.status = response.status;
        throw problem;
    }
    return body;
}

/** Count a number up to its new value.
 *
 * The animation is decoration; landing on the correct number is not. Browsers
 * do not run requestAnimationFrame callbacks while a page is hidden, and a page
 * can be hidden *after* the animation starts — which froze the displayed figure
 * at the previous applicant's risk while every other field showed the new one.
 * So the final value is always written, by whichever of the two paths gets
 * there first:
 *
 *   - requestAnimationFrame drives the visible tween;
 *   - a setTimeout (which still fires in a hidden page, merely throttled)
 *     guarantees the element converges even if no frame is ever painted.
 */
function animateNumber(el, from, to, format, ms = 500) {
    // Token guards against two overlapping animations on the same element
    // fighting over its content; only the newest one may write.
    const token = (el._animToken = (el._animToken || 0) + 1);
    const settle = () => {
        if (el._animToken !== token) return;
        el._animToken = token + 0.5;   // mark this animation finished
        el.innerHTML = format(to);
    };

    if (REDUCED_MOTION || document.visibilityState !== 'visible'
        || from === null || Math.abs(to - from) < 0.05) {
        settle();
        return;
    }

    const start = performance.now();
    const step = (now) => {
        if (el._animToken !== token) return;
        const t = Math.min((now - start) / ms, 1);
        if (t >= 1) { settle(); return; }
        el.innerHTML = format(from + (to - from) * (1 - Math.pow(1 - t, 3)));
        requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
    setTimeout(settle, ms + 80);
}

function fillRange(input) {
    const min = Number(input.min), max = Number(input.max);
    const ratio = max > min ? ((Number(input.value) - min) / (max - min)) * 100 : 0;
    input.style.setProperty('--fill', `${ratio}%`);
}

/* Inline messaging. Replaces the alert() dialogs, which interrupted the user
   and dropped the per-field detail the API returns. */
function showAlert(container, message, details, variant = 'warning') {
    clearAlert(container);
    const box = document.createElement('div');
    box.className = `rejected-note alert-inline${variant === 'danger' ? ' is-danger' : ''}`;
    box.setAttribute('role', 'alert');
    const list = details && details.length
        ? `<ul>${details.map(d => `<li>${escapeHtml(d)}</li>`).join('')}</ul>` : '';
    box.innerHTML = `<div><strong>${escapeHtml(message)}</strong>${list}</div>`;
    container.prepend(box);
}
function clearAlert(container) {
    $$('.alert-inline', container).forEach(el => el.remove());
}

function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, c => (
        { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
    ));
}

/* ---------------------------------------------------------------- 3. Tabs */

function initTabs() {
    const tabs = $$('.tab');

    const select = (tab) => {
        tabs.forEach(t => {
            const on = t === tab;
            t.setAttribute('aria-selected', String(on));
            t.tabIndex = on ? 0 : -1;
            $(`#${t.getAttribute('aria-controls')}`).hidden = !on;
        });
        // Charts sized while their panel was hidden measure zero; re-fit on show.
        requestAnimationFrame(() => Object.values(charts).forEach(c => c && c.resize()));

        // Populate a panel the first time it is opened, rather than leaving it
        // showing placeholder dashes until the user touches a control.
        if (tab.id === 'tab-model' && !state.modelInfo) loadModelInfo();
        if (tab.id === 'tab-simulate' && state.model) runSimulation();
    };

    tabs.forEach(tab => {
        tab.addEventListener('click', () => select(tab));
        // Arrow-key navigation, per the ARIA tabs pattern. The old tab strip was
        // a row of plain buttons with no roles and no keyboard model.
        tab.addEventListener('keydown', (e) => {
            const i = tabs.indexOf(tab);
            let next = null;
            if (e.key === 'ArrowRight') next = tabs[(i + 1) % tabs.length];
            if (e.key === 'ArrowLeft')  next = tabs[(i - 1 + tabs.length) % tabs.length];
            if (e.key === 'Home')       next = tabs[0];
            if (e.key === 'End')        next = tabs[tabs.length - 1];
            if (next) { e.preventDefault(); select(next); next.focus(); }
        });
    });

    // Hero calls-to-action: open the named view and bring it into focus.
    $$('[data-goto-tab]').forEach(btn => btn.addEventListener('click', () => {
        const tab = $(`#${btn.dataset.gotoTab}`);
        if (!tab) return;
        select(tab);
        $('.tabs').scrollIntoView({ behavior: 'smooth', block: 'start' });
        tab.focus({ preventScroll: true });
    }));
}

/* ------------------------------------------------------- 4. Model switcher */

async function initModels() {
    const pill = $('#statusPill'), text = $('#statusText');
    try {
        const health = await api('/health');
        state.models = Object.keys(health.models || {});
        state.model = state.models.includes('lightgbm') ? 'lightgbm' : state.models[0];
        text.textContent = `${health.model_version} · ${health.status}`;
        pill.classList.toggle('is-down', health.status !== 'ok');
    } catch (err) {
        pill.classList.add('is-down');
        text.textContent = 'Model unavailable';
        showAlert($('#panel-assess'), 'The scoring service is not available.',
            [err.message, 'Train a model with: python -m canborrow.training.train --promote'], 'danger');
        return;
    }

    const label = { lightgbm: 'LightGBM', logistic_regression: 'Logistic Regression' };
    [$('#modelSelect'), $('#modelSelectMobile')].forEach(select => {
        select.innerHTML = state.models
            .map(m => `<option value="${m}"${m === state.model ? ' selected' : ''}>${label[m] || m}</option>`)
            .join('');
        select.addEventListener('change', (e) => {
            state.model = e.target.value;
            $$('#modelSelect, #modelSelectMobile').forEach(s => { s.value = state.model; });
            state.modelInfo = null;
            if (!$('#panel-model').hidden) loadModelInfo();
            if (state.lastResult) evaluate();
            if (state.baseline) runSimulation();
        });
    });
}

/* ------------------------------------------------------------- 5. The form */

const FIELDS = ['Age', 'Education', 'MonthsEmployed', 'EmploymentType', 'Income', 'CreditScore',
                'NumCreditLines', 'DTIRatio', 'LoanAmount', 'InterestRate', 'LoanTerm', 'LoanPurpose'];

function readForm() {
    const data = {};
    FIELDS.forEach(name => { data[name] = $(`#${name}`).value; });
    data.HasMortgage = $('input[name="HasMortgage"]:checked').value;
    data.HasCoSigner = $('input[name="HasCoSigner"]:checked').value;
    return data;
}

function writeForm(values) {
    Object.entries(values).forEach(([key, value]) => {
        if (key === 'HasMortgage' || key === 'HasCoSigner') {
            const radio = $(`input[name="${key}"][value="${value}"]`);
            if (radio) radio.checked = true;
            return;
        }
        const field = $(`#${key}`);
        if (field) field.value = value;
    });
    $('#DTIRatioRange').value = $('#DTIRatio').value;
    refreshDerived();
}

const SCORE_BANDS = [
    [800, 'excellent', 'Exceptional'], [740, 'very-good', 'Very good'],
    [670, 'good', 'Good'], [580, 'fair', 'Fair'], [0, 'poor', 'Poor'],
];

/* Live derived readouts. Each turns a raw number into something an underwriter
   can judge without doing arithmetic in their head. */
function refreshDerived() {
    const score = Number($('#CreditScore').value);
    const band = SCORE_BANDS.find(([min]) => score >= min) || SCORE_BANDS.at(-1);
    const bandEl = $('#scoreBand');
    bandEl.textContent = Number.isFinite(score) ? band[2] : '';
    bandEl.dataset.band = band[1];

    const income = Number($('#Income').value);
    $('[data-monthly-income]').textContent = Number.isFinite(income) && income > 0
        ? `${money(income / 12)} / month` : '';

    const months = Number($('#MonthsEmployed').value);
    $('[data-tenure]').textContent = Number.isFinite(months)
        ? (months >= 12 ? `${(months / 12).toFixed(1)} years` : `${months} months`) : '';

    // Collapsed sections keep a one-line summary so nothing is hidden outright.
    $('[data-summary="applicant"]').textContent =
        `${$('#Age').value} · ${$('#EmploymentType').value}`;
    $('[data-summary="financial"]').textContent =
        `${money(income)} · ${score} score`;
    $('[data-summary="loan"]').textContent =
        `${money($('#LoanAmount').value)} · ${$('#InterestRate').value}% · ${$('#LoanTerm').value}mo`;
}

function initForm() {
    const form = $('#applicantForm');

    form.addEventListener('input', debounce(refreshDerived, 60));
    form.addEventListener('change', refreshDerived);

    // Two-way binding between the DTI slider and its numeric input.
    const range = $('#DTIRatioRange'), number = $('#DTIRatio');
    range.addEventListener('input', () => { number.value = range.value; fillRange(range); refreshDerived(); });
    number.addEventListener('input', () => { range.value = number.value; fillRange(range); });
    fillRange(range);

    form.addEventListener('submit', (e) => { e.preventDefault(); evaluate(); });
    $('#emptyEvaluateBtn').addEventListener('click', () => evaluate());

    // Submit from anywhere in the form.
    form.addEventListener('keydown', (e) => {
        if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') { e.preventDefault(); evaluate(); }
    });
    $('#formHint').innerHTML = `Or press <kbd>${IS_MAC ? '⌘' : 'Ctrl'}</kbd> + <kbd>Enter</kbd>`;

    $$('[data-preset]').forEach(btn => {
        btn.addEventListener('click', () => { writeForm(PRESETS[btn.dataset.preset]); evaluate(); });
    });
    $('#randomSampleBtn').addEventListener('click', loadRandomSample);

    refreshDerived();
}

/* Nigerian starting profiles. Amounts are in Naira; annual income is monthly
   take-home x 12. */
const PRESETS = {
    // Federal civil servant on IPPIS payroll, school-fees loan repaid by deduction.
    civil: {
        Age: 45, Education: "HND/Bachelor's", EmploymentType: 'Civil Servant', MonthsEmployed: 168,
        Income: 3600000, CreditScore: 700, NumCreditLines: 1, DTIRatio: 0.22,
        LoanAmount: 900000, InterestRate: 26, LoanTerm: '9', LoanPurpose: 'School Fees',
        HasMortgage: 'No', HasCoSigner: 'Yes',
    },
    // Private-sector professional in Lagos financing a year's rent upfront.
    salaried: {
        Age: 32, Education: "HND/Bachelor's", EmploymentType: 'Salaried (Private)', MonthsEmployed: 40,
        Income: 9600000, CreditScore: 690, NumCreditLines: 2, DTIRatio: 0.28,
        LoanAmount: 3500000, InterestRate: 29, LoanTerm: '12', LoanPurpose: 'Rent',
        HasMortgage: 'No', HasCoSigner: 'No',
    },
    // Market trader restocking goods.
    trader: {
        Age: 41, Education: 'Secondary (SSCE)', EmploymentType: 'Trader/Artisan', MonthsEmployed: 120,
        Income: 4800000, CreditScore: 610, NumCreditLines: 1, DTIRatio: 0.30,
        LoanAmount: 1000000, InterestRate: 34, LoanTerm: '9', LoanPurpose: 'Business',
        HasMortgage: 'No', HasCoSigner: 'Yes',
    },
    // First job after NYSC, thin credit file.
    graduate: {
        Age: 25, Education: "HND/Bachelor's", EmploymentType: 'Salaried (Private)', MonthsEmployed: 8,
        Income: 2400000, CreditScore: 580, NumCreditLines: 0, DTIRatio: 0.15,
        LoanAmount: 400000, InterestRate: 32, LoanTerm: '6', LoanPurpose: 'Other',
        HasMortgage: 'No', HasCoSigner: 'Yes',
    },
    // Unemployed applicant seeking a large short-term digital loan.
    highrisk: {
        Age: 23, Education: 'Secondary (SSCE)', EmploymentType: 'Unemployed', MonthsEmployed: 1,
        Income: 900000, CreditScore: 450, NumCreditLines: 4, DTIRatio: 0.65,
        LoanAmount: 600000, InterestRate: 85, LoanTerm: '3', LoanPurpose: 'Medical',
        HasMortgage: 'No', HasCoSigner: 'No',
    },
};

async function loadRandomSample() {
    try {
        const data = await api('/api/sample-records');
        const samples = data.samples || [];
        if (!samples.length) return;
        const record = samples[Math.floor(Math.random() * samples.length)];
        writeForm({
            Age: record.Age, Education: record.Education, EmploymentType: record.EmploymentType,
            MonthsEmployed: record.MonthsEmployed, Income: Math.round(record.Income),
            CreditScore: record.CreditScore, NumCreditLines: record.NumCreditLines,
            DTIRatio: record.DTIRatio, LoanAmount: Math.round(record.LoanAmount),
            InterestRate: record.InterestRate, LoanTerm: String(record.LoanTerm),
            LoanPurpose: record.LoanPurpose, HasMortgage: record.HasMortgage,
            HasCoSigner: record.HasCoSigner,
        });
        evaluate();
    } catch (err) {
        showAlert($('#panel-assess'), 'Could not load a sample record.', [err.message]);
    }
}

/* --------------------------------------------------------- 6. Evaluation */

let evaluating = false;

async function evaluate() {
    if (evaluating) return;
    evaluating = true;

    const empty = $('#resultEmpty'), loading = $('#resultLoading'), card = $('#verdictCard');
    const first = card.classList.contains('hidden');
    clearAlert($('#panel-assess'));

    empty.classList.add('hidden');
    if (first) { loading.classList.remove('hidden'); } else { card.classList.add('is-busy'); }
    $('#submitBtn').disabled = true;

    try {
        const payload = { ...readForm(), model_type: state.model };
        const data = await api('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });
        renderVerdict(data.result);
        // Keep the simulator anchored to the most recent real assessment.
        state.baseline = { input: readForm(), probability: data.result.default_probability };
        syncSimulatorFromForm();
    } catch (err) {
        loading.classList.add('hidden');
        if (card.classList.contains('hidden')) empty.classList.remove('hidden');
        showAlert($('#panel-assess'),
            err.code === 'validation_failed' ? 'Some values need fixing before this can be scored.' : err.message,
            err.details, err.code === 'validation_failed' ? 'warning' : 'danger');
        markInvalidFields(err.details || []);
    } finally {
        evaluating = false;
        $('#submitBtn').disabled = false;
        card.classList.remove('is-busy');
    }
}

/* The API reports one message per offending field; point at the actual input
   rather than leaving the user to find it. */
function markInvalidFields(details) {
    $$('.control, input, select', $('#applicantForm')).forEach(el => el.classList.remove('is-invalid'));
    let firstBad = null;
    details.forEach(message => {
        const name = String(message).split(' ')[0];
        const field = $(`#${CSS.escape(name)}`);
        if (field) { field.classList.add('is-invalid'); firstBad = firstBad || field; }
    });
    if (firstBad) {
        firstBad.closest('details')?.setAttribute('open', '');
        firstBad.focus({ preventScroll: false });
    }
}

const ARC_LENGTH = 2 * Math.PI * 52;
const SCALE_MAX = 40;   // the risk scale tops out well above the base rate

function renderVerdict(result) {
    const previous = state.lastResult ? state.lastResult.default_probability : null;
    state.lastResult = result;

    $('#resultLoading').classList.add('hidden');
    $('#resultEmpty').classList.add('hidden');
    const card = $('#verdictCard');
    card.classList.remove('hidden');

    const tier = result.risk_tier;
    card.style.setProperty('--tier-color', TIER_COLOR[tier] || 'var(--accent)');

    const badge = $('#tierBadge');
    badge.className = `badge ${TIER_BADGE[tier] || 'badge-neutral'}`;
    badge.textContent = tier;
    $('#readoutTier').textContent = '';
    $('#verdictTime').textContent = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    animateNumber($('#probValue'), previous, result.default_probability,
        v => `${v.toFixed(2)}<sup>%</sup>`);

    // Arc is scaled to the same 0–40% window as the bar below it, so the two
    // representations agree instead of using different implicit maxima.
    const ratio = Math.min(result.default_probability / SCALE_MAX, 1);
    $('#readoutArc').style.strokeDashoffset = String(ARC_LENGTH * (1 - ratio));

    const base = result.decision_policy.portfolio_base_rate;
    const multiple = base > 0 ? result.default_probability / base : 0;
    $('#probCaption').textContent = multiple
        ? `Probability of default — ${multiple.toFixed(1)}× the portfolio base rate`
        : 'Probability of default';

    $('#verdictHeadline').textContent = result.verdict;
    $('#verdictDetail').textContent = result.verdict_desc;

    $('#riskMarker').style.left = `${Math.min(result.default_probability / SCALE_MAX, 1) * 100}%`;
    $('#baseRateMark').style.left = `${Math.min(base / SCALE_MAX, 1) * 100}%`;
    $('#baseRateLabel').textContent = `base rate ${pct(base)}`;
    $('#scaleMaxLabel').textContent = `${SCALE_MAX}%+`;

    const fm = result.financial_metrics;
    $('#mPayment').innerHTML = `${money(fm.estimated_monthly_payment)} <small>/mo</small>`;
    $('#mPti').textContent = pct(fm.payment_to_income_ratio);
    $('#mLti').textContent = pct(fm.loan_to_income_ratio);
    $('#mResidual').innerHTML = `${money(fm.residual_monthly_income)} <small>/mo</small>`;

    renderDrivers(result.reason_codes || []);
    renderProvenance(result);

    // On a single-column layout the result sits below the whole form, so
    // evaluating appears to do nothing. Bring it into view. On wide screens the
    // result panel is already pinned beside the form and must not move.
    if (window.matchMedia('(max-width: 1180px)').matches) {
        // 'smooth' is a no-op while the page is hidden, so a user who tabs away
        // mid-request would come back to an unscrolled page. Fall back to an
        // instant jump in that case, same guard as animateNumber.
        const smooth = !REDUCED_MOTION && document.visibilityState === 'visible';
        card.scrollIntoView({ behavior: smooth ? 'smooth' : 'auto', block: 'start' });
    }
}

function renderDrivers(reasons) {
    const list = $('#driversList');
    list.innerHTML = '';
    if (!reasons.length) {
        list.innerHTML = '<li class="hint">No single factor dominates this profile.</li>';
        return;
    }
    const peak = Math.max(...reasons.map(r => Math.abs(r.effect)), 0.0001);
    reasons.forEach(reason => {
        const up = reason.direction === 'increases';
        const li = document.createElement('li');
        li.className = `driver ${up ? 'is-negative' : 'is-positive'}`;
        li.innerHTML = `
            <span class="driver-icon" aria-hidden="true">${up ? '▲' : '▼'}</span>
            <span class="driver-text"><span class="driver-code">${escapeHtml(reason.code)}</span>${escapeHtml(reason.text)}</span>
            <span class="driver-bar" role="img" aria-label="${up ? 'increases' : 'reduces'} risk, magnitude ${Math.abs(reason.effect).toFixed(3)}">
                <span style="width:${(Math.abs(reason.effect) / peak) * 100}%"></span>
            </span>`;
        list.appendChild(li);
    });
}

function renderProvenance(result) {
    const policy = result.decision_policy || {};
    $('#provenance').innerHTML = [
        ['Model', result.model_key],
        ['Version', result.model_version],
        ['Calibration', (result.calibration || {}).method || 'none'],
        ['Decline at', `${(policy.threshold * 100).toFixed(1)}%`],
    ].map(([k, v]) => `<span>${k}: <code>${escapeHtml(v)}</code></span>`).join('');
}

/* --------------------------------------------------- 7. What-if simulator */

const SIM_INPUTS = ['#simIncome', '#simLoan', '#simRate', '#simCredit', '#simDti'];

function initSimulator() {
    SIM_INPUTS.forEach(sel => {
        const input = $(sel);
        input.addEventListener('input', () => { fillRange(input); updateSimLabels(); debouncedSimulate(); });
    });
    $$('input[name="simCoSigner"]').forEach(r => r.addEventListener('change', () => runSimulation()));
    $('#simResetBtn').addEventListener('click', () => { syncSimulatorFromForm(); runSimulation(); });

    $$('[data-curve]').forEach(btn => btn.addEventListener('click', () => {
        state.curveField = btn.dataset.curve;
        $$('[data-curve]').forEach(b => b.classList.toggle('is-active', b === btn));
        drawSensitivityCurve();
    }));

    syncSimulatorFromForm();
}

function syncSimulatorFromForm() {
    const form = readForm();
    $('#simIncome').value = form.Income;
    $('#simLoan').value   = form.LoanAmount;
    $('#simRate').value   = form.InterestRate;
    $('#simCredit').value = form.CreditScore;
    $('#simDti').value    = form.DTIRatio;
    $(`input[name="simCoSigner"][value="${form.HasCoSigner}"]`).checked = true;
    SIM_INPUTS.forEach(sel => fillRange($(sel)));
    updateSimLabels();
}

function updateSimLabels() {
    $('#simIncomeVal').textContent = money($('#simIncome').value);
    $('#simLoanVal').textContent   = money($('#simLoan').value);
    $('#simRateVal').textContent   = `${Number($('#simRate').value).toFixed(1)}%`;
    $('#simCreditVal').textContent = $('#simCredit').value;
    $('#simDtiVal').textContent    = `${Math.round(Number($('#simDti').value) * 100)}%`;
}

function simulatedApplication() {
    return {
        ...readForm(),
        Income: $('#simIncome').value,
        LoanAmount: $('#simLoan').value,
        InterestRate: $('#simRate').value,
        CreditScore: $('#simCredit').value,
        DTIRatio: $('#simDti').value,
        HasCoSigner: $('input[name="simCoSigner"]:checked').value,
    };
}

const debouncedSimulate = debounce(() => runSimulation(), 180);

async function runSimulation() {
    if (!state.model) return;
    try {
        const data = await api('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ ...simulatedApplication(), model_type: state.model }),
        });
        // Opening the simulator without a prior assessment still needs a
        // reference point; the first simulated result becomes it.
        if (!state.baseline) {
            state.baseline = { input: simulatedApplication(), probability: data.result.default_probability };
        }
        state.baseRate = data.result.decision_policy.portfolio_base_rate;
        renderSimulation(data.result);
        drawSensitivityCurve();
    } catch (err) {
        if (err.code !== 'validation_failed') console.error(err);
    }
}

function renderSimulation(result) {
    const card = $('#panel-simulate');
    card.style.setProperty('--tier-color', TIER_COLOR[result.risk_tier] || 'var(--accent)');

    const previous = Number(String($('#simProb').textContent).replace('%', '')) || null;
    animateNumber($('#simProb'), previous, result.default_probability, v => `${v.toFixed(2)}%`, 320);

    const badge = $('#simTier');
    badge.className = `badge ${TIER_BADGE[result.risk_tier] || 'badge-neutral'}`;
    badge.textContent = result.risk_tier;

    const baseline = state.baseline ? state.baseline.probability : null;
    const shift = $('#simShift');
    if (baseline === null) {
        shift.textContent = 'no baseline';
        shift.className = 'sim-shift';
    } else {
        const delta = result.default_probability - baseline;
        if (Math.abs(delta) < 0.01) {
            // Do not draw a direction arrow for a move that did not happen.
            shift.textContent = 'at baseline';
            shift.className = 'sim-shift';
        } else {
            shift.textContent = `${delta > 0 ? '▲' : '▼'} ${Math.abs(delta).toFixed(2)} pts vs baseline`;
            shift.className = `sim-shift ${delta > 0 ? 'is-up' : 'is-down'}`;
        }
    }

    $('#simPayment').innerHTML = `${money(result.financial_metrics.estimated_monthly_payment)} <small>/mo</small>`;
    $('#simPti').textContent = pct(result.financial_metrics.payment_to_income_ratio);

    const lever = (result.reason_codes || []).find(r => r.direction === 'increases');
    const advice = $('#simAdvice');
    if (lever) {
        $('#simAdviceText').textContent = `Largest remaining drag: ${lever.text.toLowerCase()}.`;
        advice.hidden = false;
    } else {
        advice.hidden = true;
    }
}

/* Sweep one variable across its range in a single batch request. This is the
   feature the old "sensitivity simulator" was missing: it showed one number
   and never showed a response. */
const CURVE_RANGES = {
    CreditScore:  { min: 300, max: 850, step: 25, fmt: v => String(v) },
    InterestRate: { min: 10,  max: 100, step: 5,  fmt: v => `${v}%` },
    LoanAmount:   { min: 250000, max: 20250000, step: 1000000, fmt: v => moneyShort(v) },
    DTIRatio:     { min: 0.02, max: 0.95, step: 0.0465, fmt: v => `${Math.round(v * 100)}%` },
    Income:       { min: 1200000, max: 37200000, step: 1800000, fmt: v => moneyShort(v) },
};

/* Draws the portfolio base rate as a dashed rule across the plot area, and
   labels it. Implemented as a plugin rather than a dataset so it takes no part
   in axis scaling — as a dataset it pushed the y-axis to ~12% and squashed a
   curve that lives between 3% and 6%. Skipped when it falls outside the range. */
function baseRateOverlay(baseRate, colour) {
    return {
        id: 'baseRateOverlay',
        afterDatasetsDraw(chart) {
            if (baseRate == null) return;
            const { ctx, chartArea, scales } = chart;
            const y = scales.y.getPixelForValue(baseRate);
            if (y < chartArea.top || y > chartArea.bottom) return;

            ctx.save();
            ctx.setLineDash([4, 4]);
            ctx.strokeStyle = colour;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(chartArea.left, y);
            ctx.lineTo(chartArea.right, y);
            ctx.stroke();

            ctx.setLineDash([]);
            ctx.fillStyle = colour;
            ctx.font = '600 11px Manrope, system-ui, sans-serif';
            ctx.textAlign = 'right';
            ctx.textBaseline = 'bottom';
            ctx.fillText(`base rate ${baseRate.toFixed(1)}%`, chartArea.right - 4, y - 3);
            ctx.restore();
        },
    };
}

const drawSensitivityCurve = debounce(async () => {
    const field = state.curveField;
    const spec = CURVE_RANGES[field];
    const base = simulatedApplication();

    const points = [];
    for (let v = spec.min; v <= spec.max + 1e-9; v += spec.step) {
        points.push(field === 'DTIRatio' ? Number(v.toFixed(3)) : Math.round(v));
    }

    let probabilities;
    try {
        const data = await api('/api/predict-batch', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                model_type: state.model,
                records: points.map((v, i) => ({ ...base, [field]: v, LoanID: `curve-${i}` })),
            }),
        });
        probabilities = data.results.map(r => r.default_prob);
    } catch (err) {
        console.error('sensitivity sweep failed', err);
        return;
    }

    const current = Number(base[field]);
    const marker = points.map(v => (Math.abs(v - current) <= spec.step / 2 ? null : null));
    const nearest = points.reduce((best, v, i) =>
        Math.abs(v - current) < Math.abs(points[best] - current) ? i : best, 0);
    marker[nearest] = probabilities[nearest];

    const css = getComputedStyle(document.body);
    const accent = css.getPropertyValue('--accent').trim();
    const grid = css.getPropertyValue('--border').trim();
    const muted = css.getPropertyValue('--text-3').trim();
    const baseRate = state.baseRate ?? (state.lastResult ? state.lastResult.decision_policy.portfolio_base_rate : null);

    const config = {
        type: 'line',
        data: {
            labels: points.map(spec.fmt),
            datasets: [
                {
                    label: 'Default risk',
                    data: probabilities,
                    borderColor: accent,
                    backgroundColor: css.getPropertyValue('--accent-soft').trim(),
                    borderWidth: 2,
                    fill: true,
                    tension: 0.35,
                    pointRadius: 0,
                    pointHoverRadius: 4,
                },
                {
                    label: 'Current',
                    data: marker,
                    borderColor: 'transparent',
                    backgroundColor: css.getPropertyValue('--text').trim(),
                    pointRadius: 6,
                    pointHoverRadius: 7,
                    showLine: false,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        title: items => `${field}: ${items[0].label}`,
                        label: item => ` ${item.raw?.toFixed(2)}% default risk`,
                    },
                },
            },
            scales: {
                x: {
                    grid: { display: false },
                    ticks: { color: muted, maxRotation: 0, autoSkipPadding: 16, font: { size: 11 } },
                },
                y: {
                    beginAtZero: true,
                    // Fit the curve, not the reference line: the base rate is
                    // painted as an overlay so it cannot flatten the shape the
                    // chart exists to show.
                    grace: '25%',
                    grid: { color: grid },
                    border: { display: false },
                    ticks: { color: muted, font: { size: 11 }, callback: v => `${v}%` },
                },
            },
        },
    };

    config.plugins = [baseRateOverlay(baseRate, muted)];

    if (charts.sensitivity) charts.sensitivity.destroy();
    charts.sensitivity = new Chart($('#sensitivityChart'), config);

    // When the base rate sits outside the plotted range the overlay is skipped,
    // so say so in words rather than dropping the context silently.
    const note = $('#curveNote');
    const peak = Math.max(...probabilities);
    if (baseRate != null && baseRate > charts.sensitivity.scales.y.max) {
        note.textContent = `Across this whole range the applicant stays below the ${baseRate.toFixed(1)}% `
            + `portfolio base rate (peak ${peak.toFixed(1)}%). The model is monotonically constrained in `
            + `each of these, so the curve can only move one way.`;
    } else {
        note.textContent = 'The model is monotonically constrained in each of these, so the curve can only move one way.';
    }
}, 120);

/* ---------------------------------------------------------- 8. Portfolio */

function initBatch() {
    const zone = $('#dropzone'), input = $('#csvInput');

    $('#chooseFileBtn').addEventListener('click', () => input.click());
    input.addEventListener('change', () => { if (input.files[0]) uploadCsv(input.files[0]); });
    $('#loadSampleBatchBtn').addEventListener('click', loadSampleBatch);

    // Drag and drop, which the interface advertised but never implemented.
    ['dragenter', 'dragover'].forEach(ev => zone.addEventListener(ev, (e) => {
        e.preventDefault(); zone.classList.add('is-over');
    }));
    ['dragleave', 'drop'].forEach(ev => zone.addEventListener(ev, (e) => {
        e.preventDefault();
        if (ev === 'dragleave' && zone.contains(e.relatedTarget)) return;
        zone.classList.remove('is-over');
    }));
    zone.addEventListener('drop', (e) => {
        const file = e.dataTransfer.files[0];
        if (file) uploadCsv(file);
    });

    $('#tableSearch').addEventListener('input', debounce((e) => {
        state.query = e.target.value.trim().toLowerCase();
        renderBatchRows();
    }, 150));

    $$('[data-filter]').forEach(btn => btn.addEventListener('click', () => {
        state.filter = btn.dataset.filter;
        $$('[data-filter]').forEach(b => {
            const on = b === btn;
            b.classList.toggle('is-active', on);
            b.setAttribute('aria-pressed', String(on));
        });
        renderBatchRows();
    }));

    // Sortable columns — the old table had a fixed order only.
    $$('#batchTable thead th[data-sort]').forEach(th => {
        th.tabIndex = 0;
        const activate = () => {
            const key = th.dataset.sort;
            const dir = state.sort.key === key && state.sort.dir === 'desc' ? 'asc' : 'desc';
            state.sort = { key, dir };
            $$('#batchTable thead th[data-sort]').forEach(other => other.setAttribute('aria-sort', 'none'));
            th.setAttribute('aria-sort', dir === 'asc' ? 'ascending' : 'descending');
            renderBatchRows();
        };
        th.addEventListener('click', activate);
        th.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); activate(); }
        });
    });

    $('#exportCsvBtn').addEventListener('click', exportResults);
}

async function uploadCsv(file) {
    const body = new FormData();
    body.append('file', file);
    body.append('model_type', state.model);
    await scoreBatch('/api/predict-batch', { method: 'POST', body });
}

async function loadSampleBatch() {
    try {
        const data = await api('/api/sample-records');
        await scoreBatch('/api/predict-batch', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ model_type: state.model, records: data.samples || [] }),
        });
    } catch (err) {
        showAlert($('#panel-batch'), 'Could not load sample records.', [err.message], 'danger');
    }
}

async function scoreBatch(url, options) {
    const panel = $('#panel-batch');
    clearAlert(panel);
    $('#loadSampleBatchBtn').disabled = true;
    $('#chooseFileBtn').disabled = true;
    try {
        const data = await api(url, options);
        state.batch = data.results || [];
        state.batchMeta = data;
        renderBatch(data);
    } catch (err) {
        showAlert(panel, err.message, err.details,
            err.code === 'validation_failed' ? 'warning' : 'danger');
    } finally {
        $('#loadSampleBatchBtn').disabled = false;
        $('#chooseFileBtn').disabled = false;
    }
}

function renderBatch(data) {
    $('#batchResults').classList.remove('hidden');
    const s = data.summary;
    $('#bTotal').textContent = s.total.toLocaleString();
    $('#bSafe').textContent = s.safe_count.toLocaleString();
    $('#bDefault').textContent = s.default_count.toLocaleString();
    $('#bRate').textContent = pct(s.default_rate);
    $('#bBase').textContent = s.portfolio_base_rate != null ? pct(s.portfolio_base_rate) : '—';

    const note = $('#rejectedNote');
    if (data.rejected_count) {
        // Rejected rows are shown, not dropped: the whole point of validating.
        note.classList.remove('hidden');
        note.innerHTML = `<div><strong>${data.rejected_count} row(s) could not be scored</strong>
            <ul>${data.rejected.slice(0, 5).map(r =>
                `<li>Row ${r.row + 1}${r.id ? ` (${escapeHtml(r.id)})` : ''}: ${escapeHtml(r.errors[0])}</li>`).join('')}
            ${data.rejected.length > 5 ? `<li>…and ${data.rejected.length - 5} more</li>` : ''}</ul></div>`;
    } else {
        note.classList.add('hidden');
    }
    renderBatchRows();
}

function visibleRows() {
    const { key, dir } = state.sort;
    return state.batch
        .filter(r => state.filter === 'all'
            || (state.filter === 'safe' && r.prediction === 0)
            || (state.filter === 'default' && r.prediction === 1))
        .filter(r => !state.query || String(r.id).toLowerCase().includes(state.query))
        .sort((a, b) => {
            const x = a[key], y = b[key];
            const cmp = typeof x === 'string' ? String(x).localeCompare(String(y)) : (x - y);
            return dir === 'asc' ? cmp : -cmp;
        });
}

function renderBatchRows() {
    const body = $('#batchTableBody');
    const rows = visibleRows();
    if (!rows.length) {
        body.innerHTML = `<tr><td colspan="7" class="td-empty">No records match this filter.</td></tr>`;
        return;
    }
    const colour = tier => TIER_COLOR[tier] || 'var(--accent)';
    body.innerHTML = rows.map(r => `
        <tr>
            <td>${escapeHtml(r.id)}</td>
            <td>${r.credit_score}</td>
            <td>${money(r.income)}</td>
            <td>${money(r.loan_amount)}</td>
            <td>${Number(r.interest_rate).toFixed(1)}%</td>
            <td>
                <span class="risk-cell">
                    <span class="risk-cell-bar"><span style="width:${Math.min(r.default_prob * 2.5, 100)}%;background:${colour(r.risk_tier)}"></span></span>
                    <span class="risk-cell-val">${r.default_prob.toFixed(1)}%</span>
                </span>
            </td>
            <td><span class="badge ${r.prediction ? 'badge-danger' : 'badge-success'}">${r.prediction ? 'Decline' : 'Approve'}</span></td>
        </tr>`).join('');
}

function exportResults() {
    const rows = visibleRows();
    if (!rows.length) return;
    const columns = ['id', 'credit_score', 'income', 'loan_amount', 'interest_rate',
                     'default_prob', 'risk_tier', 'prediction'];
    const csv = [columns.join(',')]
        .concat(rows.map(r => columns.map(c => JSON.stringify(r[c] ?? '')).join(',')))
        .join('\n');

    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
    const link = Object.assign(document.createElement('a'), {
        href: url,
        download: `scored-${state.batchMeta?.model_version || 'batch'}.csv`,
    });
    link.click();
    URL.revokeObjectURL(url);
}

/* -------------------------------------------------------- 9. Model card */

async function loadModelInfo() {
    try {
        const data = await api(`/api/model-info?model=${encodeURIComponent(state.model)}`);
        state.modelInfo = data;
        renderModelInfo(data);
    } catch (err) {
        showAlert($('#panel-model'), 'Could not load model details.', [err.message], 'danger');
    }
}

function renderModelInfo(data) {
    const details = data.model_details;
    const test = details.test_metrics || {};
    const ranking = test.ranking || {}, calib = test.calibration || {}, decision = test.decision || {};

    // These numbers exist in the API and were previously not shown anywhere.
    $('#perfGrid').innerHTML = [
        ['Average precision', ranking.average_precision?.toFixed(3), 'Primary metric at this base rate'],
        ['ROC-AUC', ranking.roc_auc?.toFixed(3), ''],
        ['KS', ranking.ks?.toFixed(3), 'Scorecard separation'],
        ['Brier', calib.brier?.toFixed(4), 'Lower is better'],
        ['Calibration error', calib.expected_calibration_error?.toFixed(4), 'Predicted vs observed'],
        ['Recall at threshold', decision.recall != null ? pct(decision.recall * 100) : null, ''],
    ].filter(([, v]) => v != null).map(([label, value, note]) => `
        <div class="metric" ${note ? `title="${escapeHtml(note)}"` : ''}>
            <span class="metric-label">${label}</span>
            <span class="metric-value">${value}</span>
        </div>`).join('');

    const policy = details.policy || {};
    $('#policyList').innerHTML = specRows([
        ['Decline threshold', `${(policy.threshold * 100).toFixed(1)}%`],
        ['Portfolio base rate', pct(policy.prevalence * 100, 2)],
        ['Tier boundaries', (policy.tier_edges || []).map(e => pct(e * 100, 1)).join(' · ')],
        ['Selection rule', policy.selection_rule],
        ['Calibration', details.calibration_method],
    ]);

    $('#specList').innerHTML = specRows([
        ['Model', details.name],
        ['Estimator', details.type],
        ['Version', details.version],
        ['Encoded features', details.features_count],
        ['Attribution', details.attribution_method],
        ['scikit-learn', (details.libraries || {}).scikit_learn],
        ['LightGBM', (details.libraries || {}).lightgbm],
    ]);

    const fairness = details.fairness || {};
    const flagged = fairness.flagged || {};
    const flags = Object.entries(flagged);
    $('#fairnessList').innerHTML = specRows([
        ['Excluded from model', (data.excluded_features?.features || []).join(', ') || '—'],
        ['Screen status', fairness.status === 'no_flags' ? 'No flags' :
            fairness.status === 'review_required' ? 'Review required' : 'Not run'],
        ...flags.map(([attr, segments]) => [`Flagged: ${attr}`, segments.join(', ')]),
    ]);

    renderImportance(details.weights || {});
}

function specRows(pairs) {
    return pairs.filter(([, v]) => v !== undefined && v !== null && v !== '')
        .map(([k, v]) => `<div class="spec"><span class="spec-key">${escapeHtml(k)}</span><span class="spec-val">${escapeHtml(v)}</span></div>`)
        .join('');
}

function renderImportance(weights) {
    // Top 14 only. Twenty-two labels in a 300px box was unreadable.
    const entries = Object.entries(weights)
        .map(([name, v]) => ({ name, score: v.score, percentage: v.percentage }))
        .sort((a, b) => b.score - a.score)
        .slice(0, 14);

    const css = getComputedStyle(document.body);
    const accent = css.getPropertyValue('--accent').trim();
    const muted = css.getPropertyValue('--text-3').trim();
    const grid = css.getPropertyValue('--border').trim();

    if (charts.importance) charts.importance.destroy();
    charts.importance = new Chart($('#importanceChart'), {
        type: 'bar',
        data: {
            labels: entries.map(e => e.name),
            datasets: [{
                data: entries.map(e => e.score),
                backgroundColor: accent,
                borderRadius: 4,
                borderSkipped: false,
                barPercentage: 0.78,
            }],
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: ctx => ` ${ctx.raw.toFixed(4)} (${entries[ctx.dataIndex].percentage}% of total)`,
                    },
                },
            },
            scales: {
                x: { grid: { color: grid }, border: { display: false }, ticks: { color: muted, font: { size: 11 } } },
                y: { grid: { display: false }, border: { display: false }, ticks: { color: css.getPropertyValue('--text-2').trim(), font: { size: 12 } } },
            },
        },
    });
}

/* --------------------------------------------------------------- 10. Boot */

document.addEventListener('DOMContentLoaded', async () => {
    if (window.Chart) {
        Chart.defaults.font.family = "'Manrope', system-ui, sans-serif";
        Chart.defaults.color = getComputedStyle(document.body).getPropertyValue('--text-3').trim();
    }
    initTabs();
    initForm();
    initBatch();
    await initModels();
    initSimulator();
});

})();
