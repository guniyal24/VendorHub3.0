// VendorHub v4 — Frontend Application
// Architecture:
//   Phase 1: Query → AI refinement → Search → Extract ALL supplier names → Show list
//   Phase 2: User selects suppliers → Analyse → Deep scrape + AI extract → Cache in DB
//   Phase 3: Details drawer / Ask AI / Rank & Compare

'use strict';

// ─── State ───────────────────────────────────────────────────────────────────

const STATE = {
  discoveryJobId: null,
  discoveryPollTimer: null,
  bulkJobId: null,
  bulkPollTimer: null,
  suppliers: [],           // All discovered SupplierCandidate[]
  analyzedIds: new Set(),  // vendor IDs that have been analyzed
  analyzedProfiles: {},    // vendorId → profile cache for Visit URL lookup
  selectedIds: new Set(),  // currently selected for bulk analysis
  queryPlan: null,
  currentQuery: '',
  currentDrawerVendorId: null,
  currentDrawerProfile: null,
  page: 1,
  pageSize: 30,
  apiConfig: null,
};

// ─── Server configuration status ──────────────────────────────────────────────

function loadKeys() {
  return {};
}

function saveSettings() {
  closeSettings();
  checkApiKeys();
}

async function checkApiKeys() {
  const notice = document.getElementById('api-key-notice');
  try {
    const health = await apiFetch('/api/health', 'GET');
    STATE.apiConfig = health.configured || {};
    const missing = [];
    if (!STATE.apiConfig.gemini) missing.push('GEMINI_API_KEY');
    if (!STATE.apiConfig.serper) missing.push('SERPER_API_KEY');
    if (!STATE.apiConfig.mongodb) missing.push('MONGODB_URI');
    else if (!STATE.apiConfig.mongodbConnected) missing.push('MongoDB connection');
    if (missing.length) {
      notice.querySelector('.notice-text').textContent = `Backend needs attention: ${missing.join(', ')}. Check .env and restart FastAPI.`;
      notice.classList.remove('hidden');
    } else {
      notice.classList.add('hidden');
    }
  } catch {
    notice.querySelector('.notice-text').textContent = 'FastAPI backend is not reachable. Start it with npm run api.';
    notice.classList.remove('hidden');
  }
}

// ─── Phase navigation ─────────────────────────────────────────────────────────

function showPhase(name) {
  document.querySelectorAll('.phase').forEach(el => el.classList.add('hidden'));
  const el = document.getElementById(`phase-${name}`);
  if (el) { el.classList.remove('hidden'); el.classList.add('active'); }
}

function goToSearch() {
  clearPolling();
  showPhase('search');
}

// ─── Phase 1: Discovery ───────────────────────────────────────────────────────

async function startDiscovery() {
  const query = document.getElementById('search-query').value.trim();
  if (!query) { toast('Please enter a search query', 'error'); return; }

  STATE.currentQuery = query;
  STATE.suppliers = [];
  STATE.analyzedIds = new Set();
  STATE.selectedIds = new Set();
  STATE.page = 1;

  showPhase('discovery');
  document.getElementById('query-plan-card').classList.add('hidden');
  setDiscoveryProgress(5, 'Sending query to AI for refinement...', '');

  try {
    const res = await apiFetch('/api/discover', 'POST', {
      query,
      country: document.getElementById('search-country').value.trim() || undefined,
      industry: document.getElementById('search-industry').value.trim() || undefined,
    });

    STATE.discoveryJobId = res.jobId;
    pollDiscovery();
  } catch (err) {
    setDiscoveryProgress(0, `Error: ${err.message}`, '');
    toast(`Discovery failed: ${err.message}`, 'error');
  }
}

function pollDiscovery() {
  const tick = async () => {
    try {
      const job = await apiFetch(`/api/discover/${STATE.discoveryJobId}`, 'GET');
      onDiscoveryUpdate(job);
    } catch (err) {
      console.error('Poll error:', err);
    }
  };
  tick();
  STATE.discoveryPollTimer = setInterval(tick, 1500);
}

function onDiscoveryUpdate(job) {
  setDiscoveryProgress(job.progress || 0, job.stage || '', '');

  if (job.queryPlan) {
    showQueryPlan(job.queryPlan);
  }

  if (job.totalFound) {
    document.getElementById('discovery-count').textContent =
      `${job.totalFound} search results collected — extracting supplier names...`;
  }

  if (job.status === 'completed') {
    clearPolling();
    STATE.suppliers = job.suppliers || [];
    STATE.queryPlan = job.queryPlan;
    showResults();
  } else if (job.status === 'error') {
    clearPolling();
    toast(`Discovery error: ${job.stage}`, 'error');
  }
}

function setDiscoveryProgress(pct, stage, sub) {
  document.getElementById('discovery-bar').style.width = `${pct}%`;
  document.getElementById('discovery-pct').textContent = `${Math.round(pct)}%`;
  document.getElementById('discovery-stage').textContent = stage;
  document.getElementById('discovery-substage').textContent = sub || '';
}

function showQueryPlan(plan) {
  const card = document.getElementById('query-plan-card');
  document.getElementById('refined-query-text').textContent = plan.refinedQuery || '';
  const terms = document.getElementById('product-terms');

  let termsHtml = (plan.productTerms || []).map(t =>
    `<span class="text-xs bg-blue-900/40 border border-blue-800/50 text-blue-300 px-2 py-0.5 rounded-full">${esc(t)}</span>`
  ).join('');

  // Show capacity spec if extracted
  if (plan.capacitySpec) {
    termsHtml = `<span class="text-xs bg-green-900/40 border border-green-700/50 text-green-300 px-2 py-0.5 rounded-full font-medium"><i class="fas fa-tachometer-alt mr-1"></i>Capacity: ${esc(plan.capacitySpec)}</span> ` + termsHtml;
  }

  // Show industry expansion
  if (plan.industryExpansion && plan.industryExpansion.length > 0) {
    termsHtml += `<span class="text-xs text-gray-500 ml-1">Searching in: </span>` +
      plan.industryExpansion.map(i =>
        `<span class="text-xs bg-purple-900/30 border border-purple-800/40 text-purple-300 px-2 py-0.5 rounded-full">${esc(i)}</span>`
      ).join('');
  }

  // Show excluded industries
  if (plan.excludeIndustries && plan.excludeIndustries.length > 0) {
    termsHtml += ` <span class="text-xs text-red-400/70 ml-1">Excluding: ${plan.excludeIndustries.map(i => esc(i)).join(', ')}</span>`;
  }

  terms.innerHTML = termsHtml;
  card.classList.remove('hidden');
}

// ─── Phase 2: Results list ───────────────────────────────────────────────────

function showResults() {
  showPhase('results');
  document.getElementById('results-count').textContent = STATE.suppliers.length;
  document.getElementById('results-query').textContent = `"${STATE.currentQuery}"`;
  document.getElementById('btn-rank').classList.add('hidden');
  renderSupplierList();
}

function renderSupplierList() {
  const sort = document.getElementById('sort-suppliers').value;
  const filter = document.getElementById('filter-suppliers').value.toLowerCase().trim();

  let list = [...STATE.suppliers];

  // Filter
  if (filter) {
    list = list.filter(s =>
      s.canonicalName.toLowerCase().includes(filter) ||
      (s.domain || '').toLowerCase().includes(filter) ||
      (s.country || '').toLowerCase().includes(filter)
    );
  }

  // Sort
  if (sort === 'confidence') {
    list.sort((a, b) => b.confidence - a.confidence);
  } else if (sort === 'name') {
    list.sort((a, b) => a.canonicalName.localeCompare(b.canonicalName));
  } else if (sort === 'analyzed') {
    list.sort((a, b) => {
      const aA = isSupplierAnalyzed(a) ? 1 : 0;
      const bA = isSupplierAnalyzed(b) ? 1 : 0;
      return bA - aA || b.confidence - a.confidence;
    });
  }

  // Pagination
  const total = list.length;
  const totalPages = Math.ceil(total / STATE.pageSize);
  STATE.page = Math.min(STATE.page, Math.max(1, totalPages));
  const start = (STATE.page - 1) * STATE.pageSize;
  const pageItems = list.slice(start, start + STATE.pageSize);

  const container = document.getElementById('supplier-list');
  if (pageItems.length === 0) {
    container.innerHTML = `
      <div class="bg-gray-900 border border-gray-700 rounded-xl p-8 text-center">
        <i class="fas fa-search text-gray-600 text-2xl mb-3"></i>
        <p class="text-white font-medium">No supplier names are visible for this filter.</p>
        <p class="text-gray-500 text-sm mt-1">Try clearing the name filter or run discovery again with a broader product term.</p>
      </div>`;
  } else {
    container.innerHTML = pageItems.map(s => buildSupplierCard(s)).join('');
  }

  // Pagination controls
  const pag = document.getElementById('pagination');
  if (totalPages > 1) {
    pag.classList.remove('hidden');
    document.getElementById('btn-prev').disabled = STATE.page <= 1;
    document.getElementById('btn-next').disabled = STATE.page >= totalPages;
    document.getElementById('page-info').textContent = `Page ${STATE.page} of ${totalPages} (${total} suppliers)`;
  } else {
    pag.classList.add('hidden');
  }

  updateSelectedCount();
}

function buildSupplierCard(supplier) {
  const isAnalyzed = isSupplierAnalyzed(supplier);
  const isSelected = STATE.selectedIds.has(supplier.id);
  const confidenceColor = supplier.confidence >= 80
    ? 'text-green-400' : supplier.confidence >= 60
    ? 'text-blue-400' : 'text-yellow-400';

  // Issue 1 Fix: Detect industry fit labels
  const industryFit = supplier.industryFitLabel || 'Relevant';
  const isBorderline = industryFit === 'Borderline';
  const isWrongIndustry = industryFit === 'Wrong';
  const skipBulk = supplier.skipBulkAnalyse === true;

  // Determine the best "visit" URL:
  // 1. If analyzed and has productPageUrl, use that
  // 2. Else if has marketplaceUrl, use that (direct product page on IndiaMart etc.)
  // 3. Else fall back to domain homepage
  const cachedProfile = STATE.analyzedProfiles && STATE.analyzedProfiles[supplier.id];
  const visitUrl = (cachedProfile && cachedProfile.productPageUrl)
    ? cachedProfile.productPageUrl
    : (supplier.marketplaceUrl || (supplier.domain ? `https://${supplier.domain}` : ''));
  const isMarketplaceVisit = visitUrl && (visitUrl.includes('indiamart.com') || visitUrl.includes('tradeindia.com') || visitUrl.includes('alibaba.com'));
  const visitLabel = isMarketplaceVisit ? 'IndiaMart' : (cachedProfile && cachedProfile.productPageUrl) ? 'Product' : 'Visit';

  // Show relevance warning if there's a known issue
  const hasRelevanceIssue = supplier.relevanceIssue && supplier.relevanceIssue.length > 3;

  // Industry fit badge
  const industryBadge = isBorderline
    ? '<span class="text-xs bg-yellow-900/40 border border-yellow-700/40 text-yellow-300 px-2 py-0.5 rounded-full flex-shrink-0" title="Mixed industry signals — skipped in Analyse All"><i class="fas fa-question-circle mr-1"></i>Borderline</span>'
    : isWrongIndustry
    ? '<span class="text-xs bg-red-900/40 border border-red-700/40 text-red-300 px-2 py-0.5 rounded-full flex-shrink-0" title="Wrong industry — excluded from Analyse All"><i class="fas fa-ban mr-1"></i>Verify Industry</span>'
    : '';

  // Card border and opacity based on industry fit
  const cardBorder = isAnalyzed ? 'border-green-800/50'
    : isWrongIndustry ? 'border-red-900/30 opacity-60'
    : isBorderline ? 'border-yellow-800/30 opacity-80'
    : hasRelevanceIssue ? 'border-yellow-800/40'
    : 'border-gray-700';

  // Analyse All skip notice
  const skipNotice = skipBulk && !isAnalyzed
    ? `<p class="text-xs text-gray-600 mt-1 italic"><i class="fas fa-info-circle mr-1"></i>Skipped in Analyse All (${industryFit.toLowerCase()} industry fit — saves tokens)</p>`
    : '';

  return `
<div class="supplier-card bg-gray-900 border ${cardBorder} rounded-xl p-4 flex items-start gap-4 hover:border-gray-600 transition-all" data-id="${esc(supplier.id)}">
  <!-- Checkbox -->
  <div class="flex-shrink-0 pt-0.5">
    <input
      type="checkbox"
      class="supplier-cb w-4 h-4 accent-blue-500"
      ${isSelected ? 'checked' : ''}
      onchange="toggleSelect('${esc(supplier.id)}', this.checked)"
    >
  </div>

  <!-- Main info -->
  <div class="flex-1 min-w-0">
    <div class="flex items-start gap-2 flex-wrap">
      <h3 class="font-semibold text-white text-sm leading-tight">${esc(supplier.canonicalName)}</h3>
      ${isAnalyzed ? '<span class="text-xs bg-green-900/50 border border-green-700/50 text-green-300 px-2 py-0.5 rounded-full flex-shrink-0"><i class="fas fa-check-circle mr-1"></i>Analysed</span>' : ''}
      ${industryBadge}
      ${!isBorderline && !isWrongIndustry && hasRelevanceIssue ? '<span class="text-xs bg-yellow-900/40 border border-yellow-700/40 text-yellow-300 px-2 py-0.5 rounded-full flex-shrink-0"><i class="fas fa-exclamation-triangle mr-1"></i>Verify</span>' : ''}
    </div>

    <div class="flex items-center gap-3 mt-1 text-xs text-gray-400 flex-wrap">
      ${supplier.domain ? `<span><i class="fas fa-globe mr-1"></i><a href="https://${esc(supplier.domain)}" target="_blank" class="text-blue-400 hover:underline">${esc(supplier.domain)}</a></span>` : ''}
      ${supplier.marketplaceUrl && !supplier.domain ? `<span><i class="fas fa-store mr-1"></i><a href="${esc(supplier.marketplaceUrl)}" target="_blank" class="text-orange-400 hover:underline">Marketplace page</a></span>` : ''}
      ${supplier.country ? `<span><i class="fas fa-map-marker-alt mr-1"></i>${esc(supplier.country)}${supplier.location ? ` · ${esc(supplier.location)}` : ''}</span>` : ''}
      <span class="${confidenceColor}"><i class="fas fa-signal mr-1"></i>${supplier.confidence}% confidence</span>
    </div>

    ${supplier.description ? `<p class="text-xs text-gray-500 mt-1.5 line-clamp-2">${esc(supplier.description)}</p>` : ''}
    ${supplier.productFit ? `<p class="text-xs text-blue-400/70 mt-1"><i class="fas fa-star mr-1"></i>${esc(supplier.productFit)}</p>` : ''}
    ${!isBorderline && !isWrongIndustry && hasRelevanceIssue ? `<p class="text-xs text-yellow-500/70 mt-1"><i class="fas fa-info-circle mr-1"></i>${esc(supplier.relevanceIssue)}</p>` : ''}
    ${skipNotice}
  </div>

  <!-- Actions -->
  <div class="flex-shrink-0 flex flex-col gap-2">
    ${isAnalyzed
      ? `<button onclick="openDetails('${esc(supplier.id)}')" class="bg-green-700 hover:bg-green-600 text-white text-xs font-medium px-3 py-1.5 rounded-lg transition-colors whitespace-nowrap">
          <i class="fas fa-eye mr-1"></i>Details
        </button>`
      : `<button onclick="analyzeOne('${esc(supplier.id)}')" class="${skipBulk ? 'bg-gray-700 hover:bg-gray-600' : 'bg-blue-600 hover:bg-blue-500'} text-white text-xs font-medium px-3 py-1.5 rounded-lg transition-colors whitespace-nowrap">
          <i class="fas fa-microscope mr-1"></i>Analyse
        </button>`
    }
    ${visitUrl
      ? `<a href="${esc(visitUrl)}" target="_blank" class="bg-gray-700 hover:bg-gray-600 text-white text-xs font-medium px-3 py-1.5 rounded-lg transition-colors text-center whitespace-nowrap">
          <i class="fas fa-external-link-alt mr-1"></i>${esc(visitLabel)}
        </a>`
      : ''
    }
  </div>
</div>`;
}

function prevPage() {
  if (STATE.page > 1) { STATE.page--; renderSupplierList(); }
}
function nextPage() {
  const total = Math.ceil(STATE.suppliers.length / STATE.pageSize);
  if (STATE.page < total) { STATE.page++; renderSupplierList(); }
}

// ─── Selection ────────────────────────────────────────────────────────────────

function toggleSelect(id, checked) {
  if (checked) STATE.selectedIds.add(id);
  else STATE.selectedIds.delete(id);
  updateSelectedCount();
}

function toggleSelectAll(checked) {
  STATE.suppliers.forEach(s => {
    if (checked) STATE.selectedIds.add(s.id);
    else STATE.selectedIds.delete(s.id);
  });
  renderSupplierList();
  updateSelectedCount();
}

function updateSelectedCount() {
  const n = STATE.selectedIds.size;
  const el = document.getElementById('selected-count');
  el.textContent = n > 0 ? `${n} selected` : '';
  document.getElementById('btn-analyze-selected').disabled = n === 0;
}

function isSupplierAnalyzed(supplier) {
  if (!supplier) return false;
  return STATE.analyzedIds.has(supplier.id) || STATE.analyzedIds.has(supplier.domain || '');
}

function markAnalyzed(profile, requestedId = '') {
  if (!profile) return;
  const ids = [requestedId, profile.id, profile.domain, ...(profile.aliases || [])].filter(Boolean);
  ids.forEach(id => {
    STATE.analyzedIds.add(id);
    STATE.analyzedProfiles[id] = profile;
  });
}

// ─── Phase 3: Analysis ────────────────────────────────────────────────────────

async function analyzeOne(vendorId) {
  const supplier = STATE.suppliers.find(s => s.id === vendorId);
  if (!supplier) return;

  // Update card to loading state
  const card = document.querySelector(`[data-id="${vendorId}"] button`);
  if (card) {
    card.disabled = true;
    card.innerHTML = '<i class="fas fa-spinner fa-spin mr-1"></i>Analysing...';
  }

  try {
    const res = await apiFetch('/api/vendors/analyze', 'POST', {
      supplier,
      query: STATE.currentQuery,
      ...keyPayload(),
    });

    markAnalyzed(res.profile, vendorId);
    renderSupplierList();
    toast(`${supplier.canonicalName} analysed! ${res.profile.scrapedPages?.length || 0} pages scraped.`, 'success');

    // Show rank button if any analyzed
    if (STATE.analyzedIds.size >= 2) {
      document.getElementById('btn-rank').classList.remove('hidden');
    }
  } catch (err) {
    toast(`Analysis failed: ${err.message}`, 'error');
    renderSupplierList();
  }
}

async function analyzeSelected() {
  const ids = Array.from(STATE.selectedIds);
  if (ids.length === 0) return;

  const suppliers = ids
    .map(id => STATE.suppliers.find(s => s.id === id))
    .filter(Boolean);

  // Start bulk analysis job
  document.getElementById('bulk-progress').classList.remove('hidden');
  document.getElementById('btn-analyze-selected').disabled = true;

  try {
    const res = await apiFetch('/api/vendors/analyze-bulk', 'POST', {
      suppliers,
      query: STATE.currentQuery,
    });

    STATE.bulkJobId = res.jobId;
    pollBulkAnalysis();
  } catch (err) {
    toast(`Bulk analysis start failed: ${err.message}`, 'error');
    document.getElementById('bulk-progress').classList.add('hidden');
    document.getElementById('btn-analyze-selected').disabled = false;
  }
}

function pollBulkAnalysis() {
  const tick = async () => {
    try {
      const job = await apiFetch(`/api/vendors/analyze-bulk/${STATE.bulkJobId}`, 'GET');
      onBulkUpdate(job);
    } catch (err) {
      console.error('Bulk poll error:', err);
    }
  };
  tick();
  STATE.bulkPollTimer = setInterval(tick, 2000);
}

function onBulkUpdate(job) {
  const pct = job.progress || 0;
  document.getElementById('bulk-stage').textContent = job.stage || '';
  document.getElementById('bulk-pct').textContent = `${pct}%`;
  document.getElementById('bulk-bar-inner').style.width = `${pct}%`;

  // Update analyzed IDs from completed list
  if (Array.isArray(job.completed)) {
    for (const id of job.completed) STATE.analyzedIds.add(id);
  }

  if (job.status === 'completed' || job.status === 'error') {
    clearInterval(STATE.bulkPollTimer);
    document.getElementById('bulk-progress').classList.add('hidden');
    document.getElementById('btn-analyze-selected').disabled = false;
    renderSupplierList();

    if (STATE.analyzedIds.size >= 2) {
      document.getElementById('btn-rank').classList.remove('hidden');
    }

    if (job.status === 'completed') {
      toast(`${job.completed?.length || 0} vendors analysed successfully!`, 'success');
    } else {
      toast(`Bulk analysis error: ${job.stage}`, 'error');
    }
  } else {
    renderSupplierList(); // Update cards in place
  }
}

// ─── Vendor Detail Drawer ─────────────────────────────────────────────────────

async function openDetails(vendorId) {
  STATE.currentDrawerVendorId = vendorId;
  STATE.currentDrawerProfile = null;

  const supplier = STATE.suppliers.find(s => s.id === vendorId);
  document.getElementById('drawer-name').textContent = supplier?.canonicalName || vendorId;

  // Show best URL in header
  const domainDisplay = supplier?.domain
    ? `https://${supplier.domain}`
    : (supplier?.marketplaceUrl ? supplier.marketplaceUrl : '');
  document.getElementById('drawer-domain').textContent = domainDisplay;

  document.getElementById('detail-drawer').classList.remove('hidden');
  switchTab('details');

  // Clear summary placeholder
  document.getElementById('drawer-summary').innerHTML =
    '<div class="text-gray-500 text-xs italic p-2">AI summary will load after analysis...</div>';

  // Try to load cached profile
  showDrawerAnalyzing(true, 'Loading cached profile...');

  try {
    const res = await apiFetch(`/api/vendors/${vendorId}`, 'GET');
    STATE.currentDrawerProfile = res.profile;
    markAnalyzed(res.profile, vendorId);
    updateDrawerHeader(res.profile);
    showDrawerAnalyzing(false);
    showDrawerDetails(res.profile);
  } catch {
    // Not analyzed yet — analyze now
    const s = STATE.suppliers.find(s => s.id === vendorId);
    if (s) {
      showDrawerAnalyzing(true, 'Deep-researching vendor... scraping official site & marketplace pages...');
      try {
        const res = await apiFetch('/api/vendors/analyze', 'POST', {
          supplier: s,
          query: STATE.currentQuery,
        });
        STATE.currentDrawerProfile = res.profile;
        markAnalyzed(res.profile, vendorId);
        updateDrawerHeader(res.profile);
        renderSupplierList();
        showDrawerAnalyzing(false);
        showDrawerDetails(res.profile);
      } catch (err) {
        showDrawerAnalyzing(false);
        document.getElementById('drawer-summary').innerHTML = `<div class="text-red-400 text-sm p-4 bg-red-900/20 rounded-lg">Analysis failed: ${esc(err.message)}</div>`;
      }
    }
  }

  // Load AI summary after profile is available
  if (STATE.currentDrawerProfile) {
    loadDrawerSummary(STATE.currentDrawerProfile.id || vendorId);
  }
}

function updateDrawerHeader(profile) {
  // Update domain link in drawer header to product page if available
  const bestUrl = profile.productPageUrl || profile.marketplaceUrl || (profile.domain ? `https://${profile.domain}` : '');
  const domainEl = document.getElementById('drawer-domain');
  if (bestUrl && domainEl) {
    domainEl.textContent = bestUrl;
    // Make it a link
    domainEl.innerHTML = `<a href="${esc(bestUrl)}" target="_blank" class="text-blue-400 hover:underline text-xs">${esc(bestUrl.substring(0, 70))}${bestUrl.length > 70 ? '…' : ''}</a>`;
  }
}

async function loadDrawerSummary(vendorId) {
  const summaryEl = document.getElementById('drawer-summary');
  summaryEl.innerHTML = '<div class="text-gray-500 text-xs italic p-2"><i class="fas fa-spinner fa-spin mr-1"></i>Generating AI vendor spec profile...</div>';
  try {
    const res = await apiFetch(`/api/vendors/${vendorId}/details`, 'POST', {
      query: STATE.currentQuery,
      ...keyPayload(),
    });

    // Issue 3 Fix: Render structured VendorSpec card if spec data available
    if (res.spec && Object.keys(res.spec).length > 0) {
      summaryEl.innerHTML = renderVendorSpecCard(res.spec, res.summary);
    } else if (res.summary) {
      summaryEl.innerHTML = renderMarkdown(res.summary);
    } else {
      summaryEl.innerHTML = '<div class="text-gray-500 text-xs italic p-2">No summary available yet.</div>';
    }
  } catch {
    summaryEl.innerHTML = '<div class="text-gray-500 text-xs italic p-2">Summary unavailable.</div>';
  }
}

/**
 * Issue 3 Fix: Render a rich, structured VendorSpec card.
 * Mirrors the gold-standard examples (McNally Bharat, Synergy Global Engineering).
 * User can read all key info without visiting the vendor website.
 */
function renderVendorSpecCard(spec, summary) {
  function val(v, fallback = null) {
    if (!v || v === 'null' || v === 'Not found' || v === 'N/A') return fallback;
    return v;
  }
  function tag(text, colorClass) {
    if (!text) return '';
    return `<span class="inline-block ${colorClass} text-xs px-2 py-0.5 rounded-full mr-1 mb-1">${esc(text)}</span>`;
  }
  function row(label, value, icon = '') {
    if (!val(value)) return '';
    return `<tr class="border-b border-gray-800/50">
      <td class="py-1.5 pr-3 text-xs text-gray-400 whitespace-nowrap align-top">${icon ? `<i class="${icon} mr-1 text-gray-600"></i>` : ''}${esc(label)}</td>
      <td class="py-1.5 text-xs text-white">${esc(value)}</td>
    </tr>`;
  }
  function listTags(arr, colorClass) {
    if (!arr || !arr.length) return '<span class="text-xs text-gray-600 italic">Not found</span>';
    return arr.map(item => tag(item, colorClass)).join('');
  }

  const dataQualityColor = (spec.dataQuality || '').startsWith('High')
    ? 'text-green-400' : (spec.dataQuality || '').startsWith('Medium')
    ? 'text-yellow-400' : 'text-red-400';

  let html = '';

  // ── Executive Summary ──────────────────────────────────────────────────
  if (summary) {
    html += `<div class="bg-blue-950/40 border border-blue-800/40 rounded-xl p-4 mb-4">
      <p class="text-xs text-blue-400 font-semibold mb-1.5"><i class="fas fa-robot mr-1.5"></i>AI PROCUREMENT BRIEF</p>
      <p class="text-sm text-gray-200 leading-relaxed">${esc(summary)}</p>
    </div>`;
  }

  // ── Data Quality Badge ─────────────────────────────────────────────────
  if (val(spec.dataQuality)) {
    html += `<div class="flex items-center gap-2 mb-3 text-xs">
      <i class="fas fa-shield-alt ${dataQualityColor}"></i>
      <span class="${dataQualityColor} font-medium">Data Quality: ${esc(spec.dataQuality)}</span>
    </div>`;
  }

  // ── Company Overview ───────────────────────────────────────────────────
  const hasCompany = val(spec.companyType) || val(spec.foundedYear) || val(spec.headOffice) || val(spec.employeeCount) || val(spec.annualRevenue);
  if (hasCompany || (spec.marketFocus && spec.marketFocus.length)) {
    html += `<div class="bg-gray-800/50 rounded-xl p-3.5 mb-3">
      <p class="text-xs font-semibold text-blue-400 mb-2 flex items-center gap-1.5"><i class="fas fa-building"></i>Company Overview</p>
      <table class="w-full">
        ${row('Type', spec.companyType, 'fas fa-id-badge')}
        ${row('Founded', spec.foundedYear, 'fas fa-calendar')}
        ${row('In Business', spec.yearsInBusiness, 'fas fa-clock')}
        ${row('Head Office', spec.headOffice, 'fas fa-map-marker-alt')}
        ${row('Employees', spec.employeeCount, 'fas fa-users')}
        ${row('Annual Revenue', spec.annualRevenue, 'fas fa-dollar-sign')}
      </table>
      ${(spec.manufacturingLocations && spec.manufacturingLocations.length) ? `
        <div class="mt-2"><span class="text-xs text-gray-400 mr-1">Plants:</span>
        ${listTags(spec.manufacturingLocations, 'bg-gray-700 text-gray-200')}</div>` : ''}
      ${(spec.marketFocus && spec.marketFocus.length) ? `
        <div class="mt-2"><span class="text-xs text-gray-400 mr-1">Markets:</span>
        ${listTags(spec.marketFocus, 'bg-indigo-900/50 border border-indigo-700/40 text-indigo-300')}</div>` : ''}
    </div>`;
  }

  // ── Product & Technical Specifications (the gold-standard spec table) ──
  const hasTechSpec = val(spec.productName) || val(spec.capacityRange) || val(spec.driveType) || val(spec.powerRange);
  if (hasTechSpec) {
    html += `<div class="bg-gray-800/50 rounded-xl p-3.5 mb-3">
      <p class="text-xs font-semibold text-teal-400 mb-2 flex items-center gap-1.5"><i class="fas fa-cogs"></i>Technical Specifications</p>
      ${val(spec.productDescription) ? `<p class="text-xs text-gray-300 mb-2 leading-relaxed">${esc(spec.productDescription)}</p>` : ''}
      ${(spec.productModels && spec.productModels.length) ? `
        <div class="mb-2"><span class="text-xs text-gray-400 mr-1">Models:</span>
        ${listTags(spec.productModels, 'bg-teal-900/30 border border-teal-700/40 text-teal-300')}</div>` : ''}
      <div class="overflow-x-auto">
        <table class="w-full">
          <tbody class="divide-y divide-gray-700/30">
            ${row('Product', spec.productName, 'fas fa-box')}
            ${row('Capacity Range', spec.capacityRange, 'fas fa-tachometer-alt')}
            ${row('Max Lift Height', spec.maxLiftHeight, 'fas fa-arrows-alt-v')}
            ${row('Max Length', spec.maxConveyingLength, 'fas fa-ruler-horizontal')}
            ${row('Drive Type', spec.driveType, 'fas fa-bolt')}
            ${row('Power Range', spec.powerRange, 'fas fa-plug')}
            ${row('Belt/Chain Speed', spec.beltChainSpeed, 'fas fa-tachometer-alt')}
            ${row('Bucket Size', spec.bucketSize, 'fas fa-ruler')}
            ${row('Bucket Material', spec.bucketMaterial, 'fas fa-cubes')}
            ${row('Casing', spec.casing, 'fas fa-shield-alt')}
            ${row('Inclination', spec.inclination, 'fas fa-level-up-alt')}
            ${row('Temp. Range', spec.temperatureRange, 'fas fa-thermometer-half')}
            ${row('Customizable', spec.customizable, 'fas fa-sliders-h')}
          </tbody>
        </table>
      </div>
    </div>`;
  }

  // ── Quality & Safety ───────────────────────────────────────────────────
  const hasCerts = (spec.certifications && spec.certifications.length) || (spec.qualityStandards && spec.qualityStandards.length) || (spec.safetyFeatures && spec.safetyFeatures.length);
  if (hasCerts) {
    html += `<div class="bg-gray-800/50 rounded-xl p-3.5 mb-3">
      <p class="text-xs font-semibold text-purple-400 mb-2 flex items-center gap-1.5"><i class="fas fa-certificate"></i>Quality & Safety</p>
      ${(spec.certifications && spec.certifications.length) ? `
        <div class="mb-2"><span class="text-xs text-gray-400 block mb-1">Certifications:</span>
        ${listTags(spec.certifications, 'bg-purple-900/40 border border-purple-700/50 text-purple-300')}</div>` : ''}
      ${(spec.qualityStandards && spec.qualityStandards.length) ? `
        <div class="mb-2"><span class="text-xs text-gray-400 block mb-1">Standards:</span>
        ${listTags(spec.qualityStandards, 'bg-blue-900/30 border border-blue-700/40 text-blue-300')}</div>` : ''}
      ${(spec.safetyFeatures && spec.safetyFeatures.length) ? `
        <div><span class="text-xs text-gray-400 block mb-1">Safety Features:</span>
        ${listTags(spec.safetyFeatures, 'bg-green-900/30 border border-green-700/40 text-green-300')}</div>` : ''}
    </div>`;
  }

  // ── Business Info & Track Record ───────────────────────────────────────
  const hasBiz = (spec.clientsServed && spec.clientsServed.length) || val(spec.minOrderQty) || val(spec.leadTime) || val(spec.warrantyPeriod) || (spec.exportCountries && spec.exportCountries.length);
  if (hasBiz) {
    html += `<div class="bg-gray-800/50 rounded-xl p-3.5 mb-3">
      <p class="text-xs font-semibold text-orange-400 mb-2 flex items-center gap-1.5"><i class="fas fa-handshake"></i>Business & Track Record</p>
      <table class="w-full mb-2">
        ${row('Min Order', spec.minOrderQty, 'fas fa-shopping-cart')}
        ${row('Lead Time', spec.leadTime, 'fas fa-clock')}
        ${row('Warranty', spec.warrantyPeriod, 'fas fa-shield-alt')}
      </table>
      ${(spec.clientsServed && spec.clientsServed.length) ? `
        <div class="mb-2"><span class="text-xs text-gray-400 block mb-1">Key Clients:</span>
        ${listTags(spec.clientsServed, 'bg-orange-900/30 border border-orange-700/40 text-orange-300')}</div>` : ''}
      ${(spec.exportCountries && spec.exportCountries.length) ? `
        <div><span class="text-xs text-gray-400 block mb-1">Export Markets:</span>
        ${listTags(spec.exportCountries, 'bg-gray-700 text-gray-200')}</div>` : ''}
    </div>`;
  }

  // ── Contact Details ────────────────────────────────────────────────────
  const hasContact = val(spec.contactEmail) || val(spec.contactPhone) || val(spec.website);
  if (hasContact) {
    html += `<div class="bg-gray-800/50 rounded-xl p-3.5 mb-3">
      <p class="text-xs font-semibold text-green-400 mb-2 flex items-center gap-1.5"><i class="fas fa-address-card"></i>Contact</p>
      <div class="space-y-1.5">
        ${val(spec.contactEmail) ? `<div class="flex items-center gap-2"><i class="fas fa-envelope text-gray-500 text-xs w-4"></i><a href="mailto:${esc(spec.contactEmail)}" class="text-blue-400 hover:underline text-xs">${esc(spec.contactEmail)}</a></div>` : ''}
        ${val(spec.contactPhone) ? `<div class="flex items-center gap-2"><i class="fas fa-phone text-gray-500 text-xs w-4"></i><span class="text-white text-xs">${esc(spec.contactPhone)}</span></div>` : ''}
        ${val(spec.website) ? `<div class="flex items-center gap-2"><i class="fas fa-globe text-gray-500 text-xs w-4"></i><a href="${esc(spec.website)}" target="_blank" class="text-blue-400 hover:underline text-xs">${esc(spec.website)}</a></div>` : ''}
      </div>
    </div>`;
  }

  // ── Missing Fields notice ─────────────────────────────────────────────
  if (spec.missingFields && spec.missingFields.length > 0) {
    html += `<div class="bg-gray-900/60 border border-gray-700/50 rounded-xl p-3 mb-3">
      <p class="text-xs text-gray-500 mb-1.5"><i class="fas fa-exclamation-circle mr-1 text-yellow-600"></i>Fields not found in scraped data:</p>
      <p class="text-xs text-gray-600">${spec.missingFields.slice(0, 8).map(f => esc(f)).join(' · ')}</p>
    </div>`;
  }

  return html || '<div class="text-gray-500 text-xs italic p-2">No structured data extracted yet.</div>';
}

function showDrawerAnalyzing(show, stage = '') {
  document.getElementById('drawer-analyzing').classList.toggle('hidden', !show);
  document.getElementById('drawer-analyzing-stage').textContent = stage;
}

function showDrawerDetails(profile) {
  // ── Company Header (quick summary bar) ──────────────────────────────────
  const claimsEl = document.getElementById('drawer-claims');

  // Group claims by category for structured display
  const grouped = {};
  for (const claim of (profile.claims || [])) {
    if (!grouped[claim.field]) grouped[claim.field] = [];
    grouped[claim.field].push(claim);
  }

  // Categorize fields for display
  const companyFields = ['founded_year', 'employees', 'annual_revenue', 'description', 'country', 'city', 'address', 'factory_size'];
  const productFields = ['product_name', 'product_models', 'product_specs', 'product_capacity', 'production_capacity', 'machinery', 'min_order', 'lead_time'];
  const businessFields = ['clients', 'past_projects', 'export_countries', 'quality_standards'];
  const reviewFields = ['reviews'];

  function renderFieldGroup(title, icon, fields, colorClass) {
    const entries = fields.flatMap(f => grouped[f] || []);
    if (entries.length === 0) return '';
    return `
      <div class="bg-gray-800/60 rounded-xl p-3 mb-3">
        <p class="text-xs font-semibold ${colorClass} mb-2 flex items-center gap-1.5">
          <i class="${icon}"></i>${title}
        </p>
        <div class="space-y-1.5">
          ${entries.map(c => `
            <div class="flex items-start gap-2">
              <span class="text-xs ${c.confidence === 'verified' ? 'text-green-400' : c.confidence === 'likely' ? 'text-blue-400' : 'text-gray-500'} flex-shrink-0 mt-0.5" title="${esc(c.confidence)}">●</span>
              <div class="flex-1 min-w-0">
                <span class="text-xs text-gray-400 uppercase mr-1">${esc(c.field.replace(/_/g, ' '))}:</span>
                <span class="text-sm text-white break-words">${esc(c.value)}</span>
              </div>
              <span class="text-xs text-gray-600 flex-shrink-0 ml-1">${esc(c.confidence)}</span>
            </div>
          `).join('')}
        </div>
      </div>`;
  }

  // All products section
  const allProds = profile.allProducts || [];
  const productFitHtml = profile.productFit
    ? `<div class="bg-blue-900/20 border border-blue-800/40 rounded-lg px-3 py-2 mb-3">
        <p class="text-xs text-blue-400 font-medium mb-1"><i class="fas fa-bullseye mr-1"></i>Product Fit for Your Query</p>
        <p class="text-sm text-white">${esc(profile.productFit)}</p>
       </div>`
    : '';

  const allProductsHtml = allProds.length > 0
    ? `<div class="bg-gray-800/60 rounded-xl p-3 mb-3">
        <p class="text-xs font-semibold text-teal-400 mb-2 flex items-center gap-1.5"><i class="fas fa-boxes"></i>All Products This Vendor Sells</p>
        <div class="flex flex-wrap gap-1.5">
          ${allProds.map(p => `<span class="bg-teal-900/30 border border-teal-800/50 text-teal-300 text-xs px-2 py-0.5 rounded-full">${esc(p)}</span>`).join('')}
        </div>
       </div>`
    : '';

  // Reviews section
  const reviewsArr = profile.reviews || [];
  const reviewsHtml = reviewsArr.length > 0
    ? `<div class="bg-gray-800/60 rounded-xl p-3 mb-3">
        <p class="text-xs font-semibold text-yellow-400 mb-2 flex items-center gap-1.5"><i class="fas fa-star"></i>Reviews & Ratings</p>
        <div class="space-y-2">
          ${reviewsArr.map(r => `
            <div class="bg-gray-700/50 rounded-lg px-3 py-2">
              <div class="flex items-center gap-2 mb-1">
                <span class="text-xs text-yellow-400 font-medium">${esc(r.platform || 'Review')}</span>
                ${r.rating ? `<span class="text-xs text-yellow-300">⭐ ${esc(String(r.rating))}</span>` : ''}
                ${r.url ? `<a href="${esc(r.url)}" target="_blank" class="ml-auto text-xs text-blue-400 hover:underline">Source ↗</a>` : ''}
              </div>
              ${r.text ? `<p class="text-xs text-gray-300">${esc(r.text.substring(0, 300))}</p>` : ''}
            </div>
          `).join('')}
        </div>
       </div>`
    : '';

  // Trust score
  const score = profile.trustScore || 0;
  const scoreColor = score >= 70 ? 'text-green-400' : score >= 50 ? 'text-blue-400' : 'text-yellow-400';
  const scoreBar = score >= 70 ? 'bg-green-500' : score >= 50 ? 'bg-blue-500' : 'bg-yellow-500';

  const scoreHtml = `
    <div class="bg-gray-800/60 rounded-xl p-3 mb-3 flex items-center gap-4">
      <div>
        <p class="text-xs text-gray-400 mb-0.5">Trust Score</p>
        <p class="text-2xl font-bold ${scoreColor}">${score}<span class="text-sm text-gray-500">/100</span></p>
      </div>
      <div class="flex-1">
        <div class="h-2 bg-gray-700 rounded-full overflow-hidden mb-1">
          <div class="h-full ${scoreBar} rounded-full" style="width:${score}%"></div>
        </div>
        <div class="flex justify-between text-xs text-gray-500">
          <span>Sources: ${profile.scoreBreakdown?.sourceCount || 0}</span>
          <span>Claims: ${profile.scoreBreakdown?.verifiedClaims || 0}</span>
          <span>Certs: ${profile.scoreBreakdown?.certificationScore || 0}</span>
        </div>
      </div>
      <div class="text-right text-xs text-gray-500">
        <div>${profile.scrapedPages?.length || 0} pages scraped</div>
        <div>${profile.sources?.length || 0} sources found</div>
      </div>
    </div>`;

  // Build quick links row
  const linksHtml = (() => {
    const links = [];
    if (profile.domain) {
      links.push(`<a href="https://${esc(profile.domain)}" target="_blank" class="inline-flex items-center gap-1 bg-gray-700 hover:bg-gray-600 text-white text-xs px-2 py-1 rounded-lg transition-colors"><i class="fas fa-globe"></i>Website</a>`);
    }
    if (profile.productPageUrl) {
      links.push(`<a href="${esc(profile.productPageUrl)}" target="_blank" class="inline-flex items-center gap-1 bg-blue-800 hover:bg-blue-700 text-white text-xs px-2 py-1 rounded-lg transition-colors"><i class="fas fa-box"></i>Product Page</a>`);
    }
    if (profile.marketplaceUrl) {
      links.push(`<a href="${esc(profile.marketplaceUrl)}" target="_blank" class="inline-flex items-center gap-1 bg-orange-800 hover:bg-orange-700 text-white text-xs px-2 py-1 rounded-lg transition-colors"><i class="fas fa-store"></i>Marketplace</a>`);
    }
    return links.length > 0
      ? `<div class="flex flex-wrap gap-2 mb-3">${links.join('')}</div>`
      : '';
  })();

  claimsEl.innerHTML = `
    <div class="space-y-1">
      ${scoreHtml}
      ${linksHtml}
      ${productFitHtml}
      ${renderFieldGroup('Company Information', 'fas fa-building text-blue-400', companyFields, 'text-blue-400')}
      ${renderFieldGroup('Products & Manufacturing', 'fas fa-industry text-teal-400', productFields, 'text-teal-400')}
      ${allProductsHtml}
      ${renderFieldGroup('Clients & Business', 'fas fa-handshake text-purple-400', businessFields, 'text-purple-400')}
      ${reviewsHtml}
    </div>`;

  // ── Contact info ───────────────────────────────────────────────────────
  const contactEl = document.getElementById('drawer-contact');
  const ci = profile.contactInfo || {};
  const yearsInBiz = profile.yearsInBusiness ? `${profile.yearsInBusiness} years in business` : '';
  const founded = profile.foundedYear ? `Est. ${profile.foundedYear}` : '';
  const employees = profile.employeeCount ? `${profile.employeeCount} employees` : '';
  const revenue = profile.annualRevenue ? `Revenue: ${profile.annualRevenue}` : '';

  const businessMeta = [founded, yearsInBiz, employees, revenue].filter(Boolean);

  contactEl.innerHTML = `
    <div class="space-y-3">
      ${businessMeta.length > 0 ? `
        <div class="bg-gray-800/60 rounded-xl p-3">
          <p class="text-xs font-semibold text-gray-400 mb-2"><i class="fas fa-info-circle mr-1"></i>Company Details</p>
          <div class="flex flex-wrap gap-2">
            ${businessMeta.map(m => `<span class="bg-gray-700 text-gray-300 text-xs px-2 py-0.5 rounded-full">${esc(m)}</span>`).join('')}
          </div>
        </div>` : ''}
      ${ci.email || ci.phone || ci.address ? `
        <div class="bg-gray-800/60 rounded-xl p-3">
          <p class="text-xs font-semibold text-green-400 mb-2"><i class="fas fa-address-card mr-1"></i>Contact Information</p>
          <div class="space-y-1.5 text-sm">
            ${ci.email ? `<div><i class="fas fa-envelope mr-2 text-gray-500 text-xs"></i><a href="mailto:${esc(ci.email)}" class="text-blue-400 hover:underline text-xs">${esc(ci.email)}</a></div>` : ''}
            ${ci.phone ? `<div><i class="fas fa-phone mr-2 text-gray-500 text-xs"></i><span class="text-white text-xs">${esc(ci.phone)}</span></div>` : ''}
            ${ci.address ? `<div><i class="fas fa-map-marker-alt mr-2 text-gray-500 text-xs"></i><span class="text-white text-xs">${esc(ci.address)}</span></div>` : ''}
          </div>
        </div>` : ''}
      ${profile.certifications && profile.certifications.length > 0 ? `
        <div class="bg-gray-800/60 rounded-xl p-3">
          <p class="text-xs font-semibold text-purple-400 mb-2"><i class="fas fa-certificate mr-1"></i>Certifications & Standards</p>
          <div class="flex flex-wrap gap-1.5">
            ${profile.certifications.map(c => `<span class="bg-purple-900/40 border border-purple-800/50 text-purple-300 text-xs px-2 py-0.5 rounded-full">${esc(c)}</span>`).join('')}
          </div>
        </div>` : ''}
    </div>`;

  // ── Sources ────────────────────────────────────────────────────────────
  const sourcesEl = document.getElementById('drawer-sources');
  if (profile.sources && profile.sources.length > 0) {
    // Separate sources by type
    const officialSrcs = profile.sources.filter(s => s.label === 'Official Site');
    const marketplaceSrcs = profile.sources.filter(s => ['IndiaMart', 'TradeIndia', 'Alibaba', 'ThomasNet', 'Kompass'].includes(s.label));
    const reviewSrcs = profile.sources.filter(s => ['Trustpilot', 'JustDial'].includes(s.label));
    const govSrcs = profile.sources.filter(s => s.tier === 'high');
    const otherSrcs = profile.sources.filter(s => !officialSrcs.includes(s) && !marketplaceSrcs.includes(s) && !reviewSrcs.includes(s) && !govSrcs.includes(s));

    function srcGroup(title, srcs, colorClass) {
      if (!srcs.length) return '';
      return `
        <div class="mb-3">
          <p class="text-xs font-medium ${colorClass} mb-1.5">${title} (${srcs.length})</p>
          <div class="space-y-1">
            ${srcs.slice(0, 8).map(s => `
              <div class="flex items-center gap-2 text-xs">
                <span class="w-1.5 h-1.5 rounded-full flex-shrink-0 ${s.tier === 'high' ? 'bg-green-400' : s.tier === 'medium-high' ? 'bg-blue-400' : 'bg-gray-500'}"></span>
                <a href="${esc(s.url)}" target="_blank" class="text-blue-400 hover:underline truncate flex-1">${esc(s.url)}</a>
                <span class="text-gray-600 flex-shrink-0">${esc(s.label)}</span>
              </div>
            `).join('')}
          </div>
        </div>`;
    }

    sourcesEl.innerHTML = `
      <h4 class="text-sm font-semibold text-gray-300 mb-3">
        <i class="fas fa-link mr-2 text-yellow-400"></i>Research Sources (${profile.sources.length})
        <span class="text-xs text-gray-500 font-normal ml-2">${profile.scrapedPages?.length || 0} pages scraped</span>
      </h4>
      <div class="max-h-72 overflow-y-auto pr-1">
        ${srcGroup('Official Website', officialSrcs, 'text-green-400')}
        ${srcGroup('Marketplace Pages', marketplaceSrcs, 'text-orange-400')}
        ${srcGroup('Reviews & Ratings', reviewSrcs, 'text-yellow-400')}
        ${srcGroup('Government / High Trust', govSrcs.filter(s => !officialSrcs.includes(s)), 'text-blue-400')}
        ${srcGroup('Other Sources', otherSrcs.slice(0, 10), 'text-gray-400')}
      </div>`;
  } else {
    sourcesEl.innerHTML = '<p class="text-xs text-gray-500">No sources collected yet.</p>';
  }

  // Raw data
  document.getElementById('raw-data').textContent = JSON.stringify(profile, null, 2);
}

function closeDrawer() {
  document.getElementById('detail-drawer').classList.add('hidden');
  STATE.currentDrawerVendorId = null;
  STATE.currentDrawerProfile = null;
}

function switchTab(name) {
  document.querySelectorAll('.drawer-tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(t => t.classList.add('hidden'));
  document.getElementById(`tab-${name}`)?.classList.add('active');
  document.getElementById(`tab-content-${name}`)?.classList.remove('hidden');
}

// ─── Ask AI ───────────────────────────────────────────────────────────────────

async function sendQuestion() {
  const input = document.getElementById('ask-input');
  const question = input.value.trim();
  if (!question || !STATE.currentDrawerVendorId) return;

  input.value = '';
  const history = document.getElementById('ask-history');

  // User message
  history.innerHTML += `
    <div class="flex justify-end">
      <div class="bg-blue-700 text-white text-sm px-3 py-2 rounded-xl max-w-xs">${esc(question)}</div>
    </div>`;

  // AI thinking
  const thinkId = `think-${Date.now()}`;
  history.innerHTML += `
    <div id="${thinkId}" class="flex gap-2">
      <div class="w-6 h-6 bg-gray-700 rounded-full flex items-center justify-center flex-shrink-0">
        <i class="fas fa-robot text-xs text-blue-400"></i>
      </div>
      <div class="bg-gray-800 text-sm px-3 py-2 rounded-xl text-gray-400 italic">
        <i class="fas fa-spinner fa-spin mr-1"></i>Thinking...
      </div>
    </div>`;
  history.scrollTop = history.scrollHeight;

  try {
    const res = await apiFetch(`/api/vendors/${STATE.currentDrawerVendorId}/ask`, 'POST', {
      query: STATE.currentQuery,
      question,
      ...keyPayload(),
    });

    document.getElementById(thinkId).innerHTML = `
      <div class="w-6 h-6 bg-gray-700 rounded-full flex items-center justify-center flex-shrink-0">
        <i class="fas fa-robot text-xs text-blue-400"></i>
      </div>
      <div class="bg-gray-800 text-sm px-3 py-2 rounded-xl text-white max-w-sm">${renderMarkdown(res.answer)}</div>`;
  } catch (err) {
    document.getElementById(thinkId).innerHTML = `
      <div class="text-red-400 text-xs px-3 py-2">Error: ${esc(err.message)}</div>`;
  }

  history.scrollTop = history.scrollHeight;
}

// ─── Rank Modal ───────────────────────────────────────────────────────────────

function showRankModal() {
  const analyzedSuppliers = STATE.suppliers.filter(isSupplierAnalyzed);
  if (analyzedSuppliers.length === 0) {
    toast('Analyse some vendors first before ranking', 'error');
    return;
  }

  document.getElementById('rank-vendor-names').innerHTML = analyzedSuppliers.map(s =>
    `<div class="py-0.5"><i class="fas fa-check text-green-400 mr-2"></i>${esc(s.canonicalName)}</div>`
  ).join('');

  document.getElementById('rank-modal').classList.remove('hidden');
  document.getElementById('rank-modal').classList.add('flex');
}

function closeRankModal() {
  document.getElementById('rank-modal').classList.add('hidden');
  document.getElementById('rank-modal').classList.remove('flex');
}

async function runRanking() {
  const objective = document.getElementById('rank-objective').value;
  const topN = parseInt(document.getElementById('rank-topn').value) || 5;
  const vendorIds = Array.from(new Set([
    ...STATE.suppliers.filter(isSupplierAnalyzed).map(s => s.id),
    ...STATE.analyzedIds,
  ]));

  const btn = document.getElementById('btn-run-rank');
  btn.disabled = true;
  btn.innerHTML = '<i class="fas fa-spinner fa-spin mr-1"></i>Ranking...';

  try {
    const res = await apiFetch('/api/vendors/rank', 'POST', {
      vendorIds,
      query: STATE.currentQuery,
      objective,
      topN,
      ...keyPayload(),
    });

    closeRankModal();
    showRankResults(res.ranking, objective);
  } catch (err) {
    toast(`Ranking failed: ${err.message}`, 'error');
  } finally {
    btn.disabled = false;
    btn.innerHTML = '<i class="fas fa-play mr-1"></i>Run Ranking';
  }
}

function showRankResults(ranking, objective) {
  const content = document.getElementById('rank-results-content');

  content.innerHTML = `
    <p class="text-sm text-gray-400 mb-5">Objective: <span class="text-white font-medium">${esc(objective)}</span></p>
    <div class="space-y-4">
      ${ranking.map((r, i) => `
        <div class="bg-gray-800 border border-gray-700 rounded-xl p-4">
          <div class="flex items-center gap-3 mb-2">
            ${rankBadge(r.rank || i + 1)}
            <div class="flex-1">
              <p class="font-semibold text-white">${esc(r.canonicalName || r.vendorId)}</p>
              ${r.topFor ? `<p class="text-xs text-blue-400">${esc(r.topFor)}</p>` : ''}
            </div>
            <div class="text-right">
              <span class="text-2xl font-bold ${r.score >= 80 ? 'text-green-400' : r.score >= 60 ? 'text-blue-400' : 'text-yellow-400'}">${r.score}</span>
              <p class="text-xs text-gray-500">/ 100</p>
            </div>
          </div>
          ${r.reason ? `<p class="text-sm text-gray-300 mb-2">${esc(r.reason)}</p>` : ''}
          ${r.risks && r.risks.length > 0 ? `
            <div class="mt-2">
              ${r.risks.map(risk => `<span class="inline-block bg-yellow-900/30 border border-yellow-800/50 text-yellow-300 text-xs px-2 py-0.5 rounded-full mr-1 mb-1"><i class="fas fa-exclamation-triangle mr-1"></i>${esc(risk)}</span>`).join('')}
            </div>` : ''}
          <button onclick="openDetails('${esc(r.vendorId)}')" class="mt-3 text-xs text-blue-400 hover:underline">
            <i class="fas fa-eye mr-1"></i>View Details
          </button>
        </div>
      `).join('')}
    </div>`;

  document.getElementById('rank-results-modal').classList.remove('hidden');
  document.getElementById('rank-results-modal').classList.add('flex');
}

function rankBadge(rank) {
  const color = rank === 1
    ? 'bg-yellow-500/15 border-yellow-500/50 text-yellow-300'
    : rank === 2
      ? 'bg-slate-400/15 border-slate-400/50 text-slate-200'
      : rank === 3
        ? 'bg-amber-700/20 border-amber-600/50 text-amber-300'
        : 'bg-gray-700 border-gray-600 text-gray-200';
  return `<span class="w-9 h-9 rounded-full border ${color} flex items-center justify-center text-sm font-bold flex-shrink-0">#${esc(rank)}</span>`;
}

function closeRankResults() {
  document.getElementById('rank-results-modal').classList.add('hidden');
  document.getElementById('rank-results-modal').classList.remove('flex');
}

// ─── Settings Modal ───────────────────────────────────────────────────────────

function showSettings() {
  const status = document.getElementById('settings-status');
  if (status) {
    const cfg = STATE.apiConfig || {};
    status.innerHTML = `
      <div class="grid grid-cols-2 gap-2 text-xs">
        ${statusPill('MongoDB', cfg.mongodb)}
        ${statusPill('DB Connected', cfg.mongodbConnected)}
        ${statusPill('Gemini', cfg.gemini)}
        ${statusPill('Serper', cfg.serper)}
        ${statusPill('Jina', cfg.jina, true)}
      </div>`;
  }
  document.getElementById('settings-modal').classList.remove('hidden');
  document.getElementById('settings-modal').classList.add('flex');
}

function closeSettings() {
  document.getElementById('settings-modal').classList.add('hidden');
  document.getElementById('settings-modal').classList.remove('flex');
}

// ─── Utilities ────────────────────────────────────────────────────────────────

function keyPayload() {
  return {};
}

function statusPill(label, ok, optional = false) {
  const styles = ok
    ? { box: 'bg-green-900/30 border-green-800/50', title: 'text-green-300', body: 'text-green-200/70' }
    : optional
      ? { box: 'bg-gray-800 border-gray-700', title: 'text-gray-300', body: 'text-gray-500' }
      : { box: 'bg-red-900/30 border-red-800/50', title: 'text-red-300', body: 'text-red-200/70' };
  const text = ok ? 'Configured' : optional ? 'Optional' : 'Missing';
  return `<div class="border rounded-lg px-3 py-2 ${styles.box}">
    <p class="${styles.title} font-medium">${esc(label)}</p>
    <p class="${styles.body}">${text}</p>
  </div>`;
}

async function apiFetch(path, method, body) {
  const opts = {
    method,
    headers: { 'Content-Type': 'application/json' },
  };
  if (body) opts.body = JSON.stringify(body);

  const url = path.startsWith('http') ? path : `${apiBaseUrl()}${path}`;
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));

  if (!res.ok) {
    throw new Error(data.error || data.detail || `HTTP ${res.status}`);
  }
  return data;
}

function apiBaseUrl() {
  const explicit = (window.VENDORHUB_API_BASE_URL || '').trim();
  if (explicit) return explicit.replace(/\/$/, '');
  if (location.protocol === 'file:' || ['5173', '5174', '5175'].includes(location.port)) {
    return 'http://localhost:8000';
  }
  return '';
}

function esc(str) {
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function renderMarkdown(text) {
  if (!text) return '';
  return esc(text)
    .replace(/^## (.+)$/gm, '<h3 class="text-sm font-semibold text-blue-400 mt-3 mb-1">$1</h3>')
    .replace(/^### (.+)$/gm, '<h4 class="text-xs font-semibold text-gray-300 mt-2 mb-0.5">$1</h4>')
    .replace(/\*\*(.+?)\*\*/g, '<strong class="text-white">$1</strong>')
    .replace(/^- (.+)$/gm, '<li class="ml-4 list-disc text-gray-300 text-sm">$1</li>')
    .replace(/\n\n/g, '</p><p class="mt-2 text-sm text-gray-300">')
    .replace(/\n/g, '<br>');
}

function toast(msg, type = 'info') {
  const el = document.getElementById('toast');
  const inner = document.getElementById('toast-inner');
  const icon = document.getElementById('toast-icon');
  const msgEl = document.getElementById('toast-msg');

  const styles = {
    success: { bg: 'bg-green-900 border border-green-700 text-green-100', icon: 'fas fa-check-circle text-green-400' },
    error: { bg: 'bg-red-900 border border-red-700 text-red-100', icon: 'fas fa-exclamation-circle text-red-400' },
    info: { bg: 'bg-gray-800 border border-gray-600 text-white', icon: 'fas fa-info-circle text-blue-400' },
  };
  const s = styles[type] || styles.info;
  inner.className = `flex items-center gap-3 px-4 py-3 rounded-xl shadow-xl text-sm font-medium ${s.bg}`;
  icon.className = `text-base ${s.icon}`;
  msgEl.textContent = msg;

  el.classList.remove('hidden');
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.add('hidden'), 4000);
}

function clearPolling() {
  if (STATE.discoveryPollTimer) clearInterval(STATE.discoveryPollTimer);
  if (STATE.bulkPollTimer) clearInterval(STATE.bulkPollTimer);
  STATE.discoveryPollTimer = null;
  STATE.bulkPollTimer = null;
}

// ─── Init ────────────────────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
  checkApiKeys();
  showPhase('search');

  // Enter key on query
  document.getElementById('search-query').addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); startDiscovery(); }
  });
});
