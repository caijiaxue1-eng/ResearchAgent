'use strict';

/* ResearchAgent workbench: choose sources → ask → watch progress → read results or follow up. */

const $ = (id) => document.getElementById(id);

function h(tag, props, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value == null || value === false) continue;
    if (key === 'class') el.className = value;
    else if (key === 'dataset') Object.assign(el.dataset, value);
    else if (key.startsWith('on') && typeof value === 'function') el.addEventListener(key.slice(2).toLowerCase(), value);
    else if (['open', 'checked', 'disabled', 'hidden', 'selected', 'value'].includes(key)) el[key] = value;
    else el.setAttribute(key, value === true ? '' : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child == null || child === false) continue;
    el.append(child instanceof Node ? child : String(child));
  }
  return el;
}

const ROLE = {main: '主 Agent', searcher: 'Searcher', reader: 'Reader', reviewer: 'Reviewer',
  'claim-reviewer': '发布前审查', 'evidence-recovery': '证据补救'};
const TOOL = {
  delegate_task: '委派子任务', get_subagent_result: '读取子任务交付', search_papers: '检索论文',
  search_citations: '追踪引用', read_paper: '读取摘要', fetch_paper_pdf: '获取 PDF',
  get_paper_outline: '查看章节', search_paper_chunks: '检索原文片段', search_comparison_evidence: '按条件分别检索',
  read_paper_chunk: '读取原文片段', read_adjacent_chunks: '补读相邻片段', register_evidence: '登记原文证据',
  register_evidence_span: '登记原文证据', read_evidence: '核对证据', search_paper_visuals: '定位图表',
  read_paper_table: '读取表格', register_table_evidence: '登记表格证据', read_paper_figure: '读取图片',
  register_figure_evidence: '登记图片证据', inspect_figure_evidence: '复核原图', read_artifact: '读取完整工具内容',
  search_memory: '检索长期记忆', read_memory: '读取长期记忆', activate_skill: '启用技能',
};
const STAGE_EVENTS = {
  run_started: '接收研究问题', report_prepared: '整理报告与引用', fallback_review_started: '报告前审查',
  fallback_review_completed: '审查完成', source_recovery: '找回来源证据', report_repair: '整理报告草稿',
  claim_revision: '改写并复核论述', run_failed: '调研中止',
};
const PHASES = [['plan', '任务规划'], ['search', '文献检索'], ['read', '证据提取'], ['review', '论述审查'], ['report', '报告生成']];
const STAGE_OF = {searcher: 'search', reader: 'read', reviewer: 'review'};
const VERDICT = {supported: '审查支持', partially_supported: '部分支持', unsupported: '证据不足',
  contradicted: '与证据冲突', uncertain: '待核查', not_run: '未审查'};
const dateFormat = new Intl.DateTimeFormat('zh-CN', {dateStyle: 'medium', timeStyle: 'short'});

const state = {
  documents: [], selected: [], scope: 'online',
  conversation: null, standaloneRun: null,
  job: null, jobKey: null,
  reports: new Map(), traces: new Map(),
  openDetails: new Set(), openNodes: new Set(), showModel: false,
  evidence: null, history: [], model: null,
  uploading: false, submitting: false, freshConversation: false,
};

/* Utilities ---------------------------------------------------------------------------------------------------- */

async function api(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error('无法连接工作台。请确认命令行窗口中的工作台仍在运行。');
  }
  let body = null;
  try { body = await response.json(); } catch { /* handled below */ }
  if (!response.ok) throw new Error(body?.error || `请求失败（HTTP ${response.status}）。`);
  if (body == null) throw new Error('工作台未返回有效数据。');
  return body;
}

const post = (url, data) => api(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)});

function store(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* storage unavailable */ }
}
function load(key, fallback) {
  try { const raw = localStorage.getItem(key); return raw == null ? fallback : JSON.parse(raw); } catch { return fallback; }
}

function short(text, limit) {
  const value = String(text ?? '').replace(/\s+/g, ' ').trim();
  return value.length > limit ? value.slice(0, limit - 1) + '…' : value;
}

function pretty(value) {
  if (value == null) return '';
  return typeof value === 'string' ? value : JSON.stringify(value, null, 2);
}

function paperById(id) { return state.documents.find((paper) => paper.id === id); }

function showError(id, message) {
  const el = $(id);
  el.textContent = message || '';
  el.hidden = !message;
}

function syncLocation() {
  const query = new URLSearchParams();
  if (state.conversation) query.set('conversation', state.conversation.id);
  else if (state.standaloneRun) query.set('run', state.standaloneRun);
  history.replaceState(null, '', '/' + (query.size ? '?' + query : ''));
}

function elapsed(since) {
  const start = Date.parse(since || '');
  if (Number.isNaN(start)) return '';
  const seconds = Math.max(0, Math.round((Date.now() - start) / 1000));
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
}

/* Sources ------------------------------------------------------------------------------------------------------ */

function carriedPapers() {
  if (state.scope === 'local' || !state.conversation) return [];
  return (state.conversation.context_papers || []).filter((paper) => !paper.local && !state.selected.includes(paper.id));
}

function orderedPapers() {
  const picked = state.selected.map((id) => ({id, title: paperById(id)?.title || '已导入论文'}));
  return [...picked, ...carriedPapers()];
}

function saveSelection() {
  if (!state.conversation) store('ra.selection', {selected: state.selected, scope: state.scope});
}

function moveSelected(id, delta) {
  const index = state.selected.indexOf(id);
  const target = index + delta;
  if (index < 0 || target < 0 || target >= state.selected.length) return;
  const next = [...state.selected];
  [next[index], next[target]] = [next[target], next[index]];
  state.selected = next;
  saveSelection();
  renderSources();
  document.querySelector(`[data-paper="${CSS.escape(id)}"] [data-move="${delta}"]`)?.focus();
}

function toggleSelected(id, checked) {
  if (checked && !state.selected.includes(id)) state.selected = [...state.selected, id];
  if (!checked) state.selected = state.selected.filter((item) => item !== id);
  if (!state.selected.length && state.scope === 'local') state.scope = 'online';
  saveSelection();
  renderSources();
}

function renderSources() {
  const known = new Set(state.documents.map((paper) => paper.id));
  state.selected = state.selected.filter((id) => known.has(id));
  const order = [...state.selected, ...state.documents.map((paper) => paper.id).filter((id) => !state.selected.includes(id))];
  const rows = order.map((id) => {
    const paper = paperById(id);
    const position = state.selected.indexOf(id);
    const selected = position >= 0;
    const box = h('input', {type: 'checkbox', checked: selected, 'aria-label': `本轮使用《${paper.title}》`,
      onchange: (event) => toggleSelected(id, event.target.checked)});
    return h('li', {class: 'paper-row' + (selected ? ' selected' : ''), dataset: {paper: id}},
      box,
      h('div', {class: 'paper-main', onclick: () => toggleSelected(id, !selected)},
        h('span', {class: 'paper-title'}, selected ? h('span', {class: 'ordinal'}, `第 ${position + 1} 篇`) : null, paper.title),
        h('span', {class: 'paper-meta'}, h('span', {}, `${paper.page_count} 页`),
          h('span', {}, `${(paper.size_bytes / 1048576).toFixed(paper.size_bytes > 1048576 ? 1 : 2)} MB`))),
      h('div', {class: 'paper-tools'},
        selected ? h('button', {type: 'button', 'data-move': '-1', disabled: position === 0, title: '上移', 'aria-label': '上移',
          onclick: () => moveSelected(id, -1)}, '↑') : null,
        selected ? h('button', {type: 'button', 'data-move': '1', disabled: position === state.selected.length - 1,
          title: '下移', 'aria-label': '下移', onclick: () => moveSelected(id, 1)}, '↓') : null,
        h('a', {href: '/api/document?id=' + encodeURIComponent(id), target: '_blank', rel: 'noopener',
          title: '在新标签页打开 PDF'}, '原文')));
  });
  $('paper-list').replaceChildren(...rows);
  const carried = carriedPapers();
  $('carried').hidden = carried.length === 0;
  $('carried-list').replaceChildren(...carried.map((paper, index) => h('li', {class: 'paper-row'},
    h('div', {class: 'paper-main'}, h('span', {class: 'paper-title'},
      h('span', {class: 'ordinal'}, `第 ${state.selected.length + index + 1} 篇`), paper.title)))));
  const local = document.querySelector('input[name="scope"][value="local"]');
  local.disabled = state.selected.length === 0;
  local.parentElement.classList.toggle('disabled', local.disabled);
  for (const input of document.querySelectorAll('input[name="scope"]')) input.checked = input.value === state.scope;
  renderOrderHint();
}

function renderOrderHint() {
  const papers = orderedPapers();
  const hint = $('order-hint');
  hint.hidden = papers.length === 0;
  if (!papers.length) return;
  const parts = papers.slice(0, 6).map((paper, index) => [h('b', {}, `第 ${index + 1} 篇`), ' ' + short(paper.title, 28)]);
  const items = parts.flatMap((part, index) => (index ? ['；', ...part] : part));
  hint.replaceChildren(state.scope === 'local' ? '只用勾选的论文。' : '勾选的论文 + arXiv。', ' ', ...items,
    papers.length > 6 ? `；另 ${papers.length - 6} 篇` : '');
}

async function refreshDocuments() {
  try {
    state.documents = await api('/api/documents');
  } catch (error) {
    $('upload-status').textContent = error.message;
  }
  renderSources();
}

async function uploadFiles(files) {
  const pdfs = Array.from(files).filter((file) => file.type === 'application/pdf' || /\.pdf$/i.test(file.name));
  if (!pdfs.length || state.uploading) return;
  state.uploading = true;
  updateComposer();
  const zone = $('drop-zone');
  zone.classList.remove('notice');
  const notes = [];
  const hadSelection = state.selected.length > 0;
  let added = 0;
  for (const file of pdfs) {
    $('upload-status').textContent = `正在解析 ${file.name}…`;
    try {
      const saved = await api('/api/documents?name=' + encodeURIComponent(file.name), {
        method: 'POST', headers: {'Content-Type': 'application/pdf'}, body: file});
      if (!paperById(saved.id)) state.documents.unshift(saved);
      if (saved.duplicate) notes.push(`「${file.name}」与已导入的《${short(saved.title, 30)}》内容相同，已合并为同一篇。`);
      else added++;
      if (!state.selected.includes(saved.id)) state.selected.push(saved.id);
      renderSources();
    } catch (error) {
      notes.push(`「${file.name}」：${error.message}`);
    }
  }
  if (!hadSelection && state.selected.length && !state.conversation) state.scope = 'local';
  saveSelection();
  renderSources();
  const summary = `新导入 ${added} 篇，已勾选 ${state.selected.length} 篇。`;
  $('upload-status').textContent = notes.length ? `${summary} ${notes.join(' ')}` : summary;
  zone.classList.toggle('notice', notes.length > 0);
  state.uploading = false;
  updateComposer();
}

/* Conversation ------------------------------------------------------------------------------------------------- */

async function openConversation(id, {restore = true, focusTurn = null} = {}) {
  state.freshConversation = false;
  state.standaloneRun = null;
  try {
    const conversation = await api('/api/conversation?id=' + encodeURIComponent(id));
    if (id !== state.conversation?.id) closeEvidence();
    state.conversation = conversation;
    if (restore) {
      const last = conversation.turns.at(-1);
      if (last) {
        state.selected = last.imports.filter((item) => paperById(item));
        state.scope = last.local_only && state.selected.length ? 'local' : 'online';
      }
    }
  } catch (error) {
    showError('form-error', error.message);
    return;
  }
  syncLocation();
  renderSources();
  renderThread();
  await loadTurnData();
  if (focusTurn) document.getElementById('turn-' + focusTurn)?.scrollIntoView({block: 'start'});
  else scrollToCurrentTurn();
}

async function reloadConversation() {
  if (!state.conversation) return;
  try {
    const conversation = await api('/api/conversation?id=' + encodeURIComponent(state.conversation.id));
    state.conversation = conversation;
  } catch { return; }
  renderSources();
  renderThread();
  await loadTurnData();
}

async function loadTurnData() {
  if (!state.conversation) return;
  for (const turn of state.conversation.turns) {
    const live = state.job?.id === turn.job_id && state.job.status === 'running';
    if (!live) await pullTrace(turn.job_id, {full: true});
    if (turn.report_id) await ensureReport(turn.report_id);
    renderTurn(turn);
  }
}

function newConversation(focus = true) {
  state.conversation = null;
  state.standaloneRun = null;
  state.freshConversation = true;
  const saved = load('ra.selection', {selected: [], scope: 'online'});
  state.selected = (saved.selected || []).filter((id) => paperById(id));
  state.scope = saved.scope === 'local' && state.selected.length ? 'local' : 'online';
  closeEvidence();
  syncLocation();
  renderSources();
  renderThread();
  $('task').value = '';
  updateCount();
  if (focus) $('task').focus();
}

function scrollToCurrentTurn() {
  const thread = $('thread');
  requestAnimationFrame(() => {
    const turn = thread.lastElementChild;
    if (!turn) return;
    if (matchMedia('(max-width: 760px)').matches) {
      turn.scrollIntoView({block: 'start'});
    } else {
      thread.scrollTop += turn.getBoundingClientRect().top - thread.getBoundingClientRect().top - 4;
    }
  });
}

/* Traces ------------------------------------------------------------------------------------------------------- */

function traceFor(jobId) {
  if (!state.traces.has(jobId)) state.traces.set(jobId, {events: [], cursor: 0, attempts: [], attempt: null, loaded: false});
  return state.traces.get(jobId);
}

async function pullTrace(jobId, {full = false} = {}) {
  const trace = traceFor(jobId);
  if (full && trace.loaded) return trace;
  let more = true;
  while (more) {
    let batch;
    try {
      batch = await api(`/api/trace?job=${encodeURIComponent(jobId)}&after=${trace.cursor}`);
    } catch {
      trace.loaded = true;
      return trace;
    }
    if (batch.attempt != null && trace.attempt != null && batch.attempt !== trace.attempt) {
      trace.events = []; trace.cursor = 0; trace.attempt = batch.attempt;
      continue;
    }
    trace.attempt = batch.attempt;
    trace.attempts = batch.attempts || [];
    const fresh = batch.events.filter((event) => event.sequence > trace.cursor);
    trace.events.push(...fresh);
    trace.cursor = Math.max(trace.cursor, batch.cursor);
    more = batch.more;
  }
  trace.loaded = true;
  return trace;
}

function buildTree(events) {
  const nodes = [];
  const tasks = new Map();
  const calls = new Map();
  const models = {main: 0};
  for (const event of events) {
    const actor = event.actor;
    const name = event.event;
    if (name === 'delegated') {
      const node = {kind: 'task', id: actor, role: event.agent_type, input: event.input, papers: event.paper_ids || [],
        status: 'running', tools: [], models: 0, failures: [], sequence: event.sequence};
      tasks.set(actor, node);
      nodes.push(node);
      continue;
    }
    if (['completed', 'partial', 'failed'].includes(name) && tasks.has(actor)) {
      Object.assign(tasks.get(actor), {status: name, output: event.output, error_code: event.error_code,
        details: event.validation_details});
      continue;
    }
    const owner = tasks.get(actor);
    if (name === 'model_request') {
      if (owner) owner.models++; else models[actor] = (models[actor] || 0) + 1;
      continue;
    }
    if (name === 'model_response') continue;
    if (name === 'model_failed') {
      const row = {kind: 'model_failed', actor, step: event.step, error: event.error, sequence: event.sequence};
      if (owner) owner.failures.push(row); else nodes.push(row);
      continue;
    }
    if (name === 'tool_call' || name === 'tool_result') {
      const key = `${actor}|${event.step}|${event.call_id}`;
      let row = calls.get(key);
      if (!row) {
        row = {kind: 'tool', actor, tool: event.tool, step: event.step, input: event.input, ok: null, sequence: event.sequence};
        calls.set(key, row);
        if (owner) owner.tools.push(row);
        else nodes.push(row);
      }
      if (name === 'tool_result') {
        Object.assign(row, {ok: event.ok, output: event.output, error_code: event.error_code});
        if (row.input == null) row.input = event.input;
      }
      continue;
    }
    nodes.push({kind: 'stage', actor, event: name, input: event.input, output: event.output, sequence: event.sequence,
      status: event.status});
  }
  // A successful delegate_task call is represented by its task node.
  const visible = nodes.filter((node) => !(node.kind === 'tool' && node.tool === 'delegate_task' && node.ok !== false));
  return {nodes: visible, tasks: [...tasks.values()], models};
}

function phaseStates(turn, events, job) {
  const reached = new Set(['plan']);
  for (const event of events) {
    if (event.event === 'delegated' && STAGE_OF[event.agent_type]) reached.add(STAGE_OF[event.agent_type]);
    if (event.event === 'fallback_review_started') reached.add('review');
    if (event.event === 'tool_result' && event.ok && event.actor === 'main' && event.tool === 'search_papers') reached.add('search');
  }
  const live = job && job.id === turn.job_id ? job : null;
  for (const phase of live?.reached || []) reached.add(phase);
  if (turn.status === 'completed') reached.add('report');
  const current = live?.status === 'running' ? live.phase : null;
  const order = PHASES.map(([key]) => key);
  const lastReached = order.filter((key) => reached.has(key)).at(-1);
  return Object.fromEntries(order.map((key) => {
    let value = reached.has(key) ? 'done' : 'idle';
    if (value === 'idle' && order.slice(order.indexOf(key) + 1).some((later) => reached.has(later))) value = 'skipped';
    if (current === key) value = 'active';
    if (['failed', 'interrupted'].includes(turn.status) && key === (live?.phase || lastReached)) value = 'error';
    return [key, value];
  }));
}

function taskSummary(task) {
  const output = task.output && typeof task.output === 'object' ? task.output : {};
  const papers = task.papers.length ? task.papers.join('、') : '';
  const objective = typeof task.input === 'object' && task.input ? task.input.objective : '';
  let what = '';
  let result = '';
  if (task.role === 'searcher') {
    what = '检索：' + short(objective, 60);
    if (Array.isArray(output.paper_ids)) result = `推荐 ${output.paper_ids.length} 篇`;
  } else if (task.role === 'reader') {
    what = `阅读 ${papers}：` + short(objective, 50);
    const ids = new Set([...(output.registered_evidence_ids || []),
      ...(Array.isArray(output.findings) ? output.findings.flatMap((item) => item?.evidence_ids || []) : [])]);
    if (ids.size) result = `登记 ${[...ids].join('、')}`;
  } else if (task.role === 'reviewer') {
    const claims = task.input && typeof task.input.claims === 'object' ? Object.keys(task.input.claims).length : 0;
    what = `审查 ${claims || ''} 条论述`.replace('  ', ' ');
    if (Array.isArray(output.reviews)) {
      const counts = {};
      for (const row of output.reviews) counts[row.verdict] = (counts[row.verdict] || 0) + 1;
      result = Object.entries(counts).map(([verdict, count]) => `${VERDICT[verdict] || verdict} ${count}`).join('，');
    }
  } else {
    what = short(objective, 60);
  }
  let why = '';
  if (task.status === 'failed' || task.status === 'partial') {
    const detail = Array.isArray(task.details) ? task.details[0] : null;
    why = [task.error_code, detail?.message || detail?.type].filter(Boolean).join('：');
  }
  return {what, result, why};
}

const STATUS = {
  running: ['进行中', 'active'], completed: ['已交付', 'good'], partial: ['部分交付', 'warn'], failed: ['失败', 'bad'],
};

function currentActivity(events) {
  const pending = new Map();
  let last = null;
  const roles = new Map([['main', 'main']]);
  for (const event of events) {
    if (event.event === 'delegated') roles.set(event.actor, event.agent_type);
    if (event.event === 'tool_call') pending.set(`${event.actor}|${event.step}|${event.call_id}`, event);
    if (event.event === 'tool_result') pending.delete(`${event.actor}|${event.step}|${event.call_id}`);
    if (['delegated', 'tool_call', 'model_request', 'fallback_review_started', 'report_prepared'].includes(event.event)) last = event;
  }
  const open = [...pending.values()].filter((event) => event.tool !== 'delegate_task').at(-1);
  const event = open || last;
  if (!event) return '正在启动调研进程…';
  const role = ROLE[roles.get(event.actor)] || ROLE[event.actor] || event.actor;
  if (event.event === 'tool_call') return `${role} 正在${TOOL[event.tool] || event.tool}`;
  if (event.event === 'delegated') return `已委派 ${ROLE[event.agent_type]}${event.paper_ids?.length ? ' 阅读 ' + event.paper_ids.join('、') : ''}`;
  if (event.event === 'model_request') return `${role} 正在思考下一步`;
  if (event.event === 'fallback_review_started') return '正在逐条审查论述与原文是否一致';
  return '正在整理报告与引用';
}

/* Thread rendering --------------------------------------------------------------------------------------------- */

function renderThread() {
  const thread = $('thread');
  $('conversation-title').textContent = state.conversation?.turns[0]?.question ? short(state.conversation.turns[0].question, 60) : '';
  if (state.standaloneRun) {
    const report = state.reports.get(state.standaloneRun);
    thread.replaceChildren(h('article', {class: 'turn'},
      h('p', {class: 'question-scope'}, '历史报告（不属于当前工作台会话）'),
      report && !report.loading ? reportView(report, null) : h('p', {class: 'loading'}, '正在读取报告…')));
    updateComposer();
    return;
  }
  const turns = state.conversation?.turns || [];
  if (!turns.length) {
    thread.replaceChildren(phaseStrip(), emptyState());
    updateComposer();
    return;
  }
  thread.replaceChildren(...turns.map((turn, index) => turnView(turn, index)));
  updateComposer();
}

function emptyState() {
  return h('section', {class: 'empty-state'},
    h('strong', {}, '等待研究任务'),
    h('p', {}, '提交问题后，执行进度和报告会显示在这里。'));
}

function phaseStrip(phases = {}) {
  return h('ol', {class: 'stepper', 'aria-label': '调研阶段'},
    PHASES.map(([key, label]) => h('li', {
      dataset: {state: phases[key] || 'pending'}, 'aria-current': phases[key] === 'active' ? 'step' : null,
    }, label)));
}

function turnView(turn, index) {
  const article = h('article', {class: 'turn', id: 'turn-' + turn.job_id});
  fillTurn(article, turn, index);
  return article;
}

function renderTurn(turn) {
  const el = document.getElementById('turn-' + turn.job_id);
  if (!el || !state.conversation) return;
  const index = state.conversation.turns.findIndex((item) => item.job_id === turn.job_id);
  const fresh = h('article', {class: 'turn', id: 'turn-' + turn.job_id});
  fillTurn(fresh, turn, index);
  el.replaceWith(fresh);
}

function fillTurn(article, turn, index) {
  const names = turn.imports.map((id) => paperById(id)?.title).filter(Boolean);
  const scope = turn.local_only ? `只用 ${names.length} 篇导入论文` : (names.length ? `${names.length} 篇导入论文 + arXiv` : 'arXiv 检索');
  article.append(
    h('div', {class: 'question'}, h('span', {class: 'question-label'}, `第 ${index + 1} 问`),
      h('p', {class: 'question-text'}, turn.question)),
    h('p', {class: 'question-scope'}, scope),
    progressView(turn));
  const live = state.job?.id === turn.job_id ? state.job : null;
  const status = live ? live.status : turn.status;
  if (status === 'running') return;
  if (turn.report_id) {
    const report = state.reports.get(turn.report_id);
    article.append(report && !report.loading ? reportView(report, turn) : h('p', {class: 'loading'}, '正在读取报告…'));
  } else if (['failed', 'interrupted'].includes(status)) {
    article.append(failureView(turn, live));
  }
}

function progressView(turn) {
  const trace = traceFor(turn.job_id);
  const live = state.job?.id === turn.job_id ? state.job : null;
  const running = live?.status === 'running';
  const tree = buildTree(trace.events);
  const phases = phaseStates(turn, trace.events, state.job);
  const calls = trace.events.filter((event) => event.event === 'model_request').length
    + trace.events.filter((event) => event.event === 'fallback_review_started').length;
  const open = state.openDetails.has(turn.job_id);
  const box = h('section', {class: 'progress', id: 'progress-' + turn.job_id, 'aria-label': '执行进度'});
  const meta = h('span', {class: 'progress-meta'},
    running ? h('span', {}, '已运行 ' + elapsed(live.started_at)) : null,
    h('span', {}, `${live?.model_calls ?? calls} 次模型调用`),
    tree.tasks.length ? h('span', {}, `${tree.tasks.length} 个子任务`) : null);
  box.append(h('div', {class: 'progress-head'},
    phaseStrip(phases),
    meta));
  if (running) box.append(h('p', {class: 'now'}, h('i', {class: 'pulse', 'aria-hidden': 'true'}), currentActivity(trace.events)));
  if (tree.tasks.length) {
    box.append(h('ul', {class: 'task-lines'}, tree.tasks.map((task) => {
      const {what, result, why} = taskSummary(task);
      const [label, tone] = STATUS[task.status] || STATUS.running;
      return h('li', {class: 'task-line'},
        h('span', {class: 'role'}, ROLE[task.role] || task.role),
        h('span', {class: 'task-what', title: what}, what, why ? h('span', {class: 'why'}, ' · ' + why) : (result ? h('span', {class: 'muted'}, ' · ' + result) : null)),
        h('span', {class: 'status', dataset: {tone}}, label));
    })));
  } else if (!running && trace.loaded && !trace.events.length) {
    box.append(h('p', {class: 'now'}, '这一轮没有保存执行记录。'));
  }
  const toggle = h('button', {type: 'button', class: 'link-button', 'aria-expanded': String(open),
    onclick: () => {
      if (open) state.openDetails.delete(turn.job_id); else state.openDetails.add(turn.job_id);
      replaceProgress(turn);
    }}, open ? '收起执行详情' : '展开执行详情');
  box.append(h('div', {class: 'progress-foot'}, toggle,
    trace.attempts?.length ? h('span', {class: 'muted', style: 'font-size:12.5px'}, `已从断点继续 ${trace.attempts.length} 次`) : null));
  if (open) box.append(detailsView(turn, trace, tree));
  return box;
}

function replaceProgress(turn) {
  const el = document.getElementById('progress-' + turn.job_id);
  if (el) el.replaceWith(progressView(turn));
}

function io(label, value, {error = false, empty = '无'} = {}) {
  const text = pretty(value);
  return h('section', {class: 'io' + (error ? ' error' : '')}, h('h4', {}, label), h('pre', {}, text || empty));
}

function nodeDetails(key, summary, body, {failed = false, stage = false} = {}) {
  const details = h('details', {class: 'node' + (failed ? ' failed' : '') + (stage ? ' stage' : ''), open: state.openNodes.has(key)});
  details.addEventListener('toggle', () => {
    if (details.open) state.openNodes.add(key); else state.openNodes.delete(key);
  });
  details.append(h('summary', {}, ...summary), h('div', {class: 'node-body'}, ...body));
  return details;
}

function toolNode(prefix, row) {
  const status = row.ok === true ? ['成功', 'good'] : row.ok === false ? ['失败', 'bad'] : ['执行中', 'active'];
  const error = row.ok === false ? row.output || {code: row.error_code} : null;
  return nodeDetails(`${prefix}:tool:${row.sequence}`, [
    h('span', {class: 'node-title'}, h('strong', {}, TOOL[row.tool] || row.tool), h('small', {}, `${row.tool}${row.step ? ' · 第 ' + row.step + ' 轮' : ''}`)),
    h('span', {class: 'status', dataset: {tone: status[1]}}, status[0])],
  [io('工具参数', row.input, {empty: '无参数'}),
    error ? io('失败原因', error, {error: true}) : io('输出', row.output, {empty: row.ok == null ? '等待工具返回…' : '无输出记录'})],
  {failed: row.ok === false});
}

function failureText(row) {
  const error = row.error || {};
  return [error.status ? `HTTP ${error.status}` : null, error.message || error.type].filter(Boolean).join('：');
}

function detailsView(turn, trace, tree) {
  const prefix = turn.job_id;
  const body = h('div', {class: 'details'});
  for (const attempt of trace.attempts || []) {
    body.append(h('p', {class: 'attempt-note'}, `第 ${attempt.attempt} 次尝试中止：${attempt.message || '未知原因'}`,
      attempt.detail ? h('code', {style: 'display:block;margin-top:4px;white-space:pre-wrap'}, attempt.detail) : null));
  }
  body.append(h('div', {class: 'details-tools'},
    h('label', {}, h('input', {type: 'checkbox', checked: state.showModel, onchange: (event) => {
      state.showModel = event.target.checked; replaceProgress(turn);
    }}), '显示模型调用次数'),
    h('span', {}, `${trace.events.length} 个事件`)));
  for (const node of tree.nodes) {
    if (node.kind === 'task') {
      const [label, tone] = STATUS[node.status] || STATUS.running;
      const {what} = taskSummary(node);
      const output = node.output && typeof node.output === 'object' ? node.output : node.output;
      const failed = node.status === 'failed';
      const children = [io('任务输入', node.input, {empty: '无独立输入记录'})];
      if (node.tools.length) {
        children.push(h('section', {class: 'io'}, h('h4', {}, `工具调用（${node.tools.length}）`),
          h('div', {class: 'tool-list'}, node.tools.map((row) => toolNode(prefix, row)))));
      }
      for (const failure of node.failures) children.push(io(`模型调用失败（第 ${failure.step} 轮）`, failureText(failure), {error: true}));
      if (node.status !== 'running') children.push(io('输出', output, {empty: '无输出记录'}));
      if (failed || node.status === 'partial') {
        const reason = {code: node.error_code, details: node.details};
        if (node.error_code || node.details) children.push(io('失败原因', reason, {error: failed}));
      }
      body.append(nodeDetails(`${prefix}:task:${node.id}`, [
        h('span', {class: 'node-title'}, h('strong', {}, ROLE[node.role] || node.role), h('small', {},
          `${node.id}${state.showModel ? ` · ${node.models} 次模型调用` : ''} · ${what}`)),
        h('span', {class: 'status', dataset: {tone}}, label)], children, {failed}));
    } else if (node.kind === 'tool') {
      body.append(toolNode(prefix, node));
    } else if (node.kind === 'model_failed') {
      body.append(nodeDetails(`${prefix}:mf:${node.sequence}`, [
        h('span', {class: 'node-title'}, h('strong', {}, '模型调用失败'), h('small', {}, `${ROLE[node.actor] || node.actor} · 第 ${node.step} 轮`)),
        h('span', {class: 'status', dataset: {tone: 'bad'}}, '失败')], [io('失败原因', failureText(node), {error: true})], {failed: true}));
    } else {
      const failed = node.event === 'run_failed';
      const title = STAGE_EVENTS[node.event] || node.event;
      body.append(nodeDetails(`${prefix}:stage:${node.sequence}`, [
        h('span', {class: 'node-title'}, h('strong', {}, title), h('small', {}, ROLE[node.actor] || node.actor)),
        h('span', {class: 'status', dataset: {tone: failed ? 'bad' : 'good'}}, failed ? '中止' : '完成')],
      [node.input != null ? io('输入', node.input) : null, io(failed ? '失败原因' : '输出', node.output, {error: failed, empty: '无输出记录'})],
      {failed, stage: !failed}));
    }
  }
  if (state.showModel) {
    body.append(h('p', {class: 'muted', style: 'font-size:12.5px'}, `主 Agent 发起 ${tree.models.main || 0} 次模型调用。`));
  }
  return body;
}

function failureView(turn, live) {
  const lines = String(live?.error || turn.error || '调研未完成。').split('\n');
  const message = lines[0];
  const detail = live?.error_detail || lines.slice(1).join('\n');
  const resumable = live ? live.resumable : turn.resumable;
  const busy = state.job?.status === 'running';
  return h('section', {class: 'failure', role: 'alert'},
    h('h3', {}, turn.status === 'interrupted' && !live ? '调研被中断' : '调研没有完成'),
    h('p', {}, message),
    detail ? h('code', {}, detail) : null,
    h('p', {class: 'muted'}, resumable ? '已保存断点。修正设置后点「从断点继续」，已完成的检索、阅读和证据会保留。'
      : '这一轮在建立断点前就停止了。修正设置后可重新提问。'),
    h('div', {class: 'failure-actions'},
      resumable ? h('button', {type: 'button', class: 'primary', disabled: busy, onclick: () => resumeTurn(turn.job_id)}, '从断点继续') : null,
      h('button', {type: 'button', class: 'secondary', onclick: () => {
        $('task').value = turn.question; updateCount(); $('task').focus();
      }}, '重新提问'),
      h('button', {type: 'button', class: 'secondary', onclick: openModelSettings}, '检查模型设置')));
}

/* Report rendering --------------------------------------------------------------------------------------------- */

async function ensureReport(run) {
  if (state.reports.has(run) && !state.reports.get(run).error) return state.reports.get(run);
  state.reports.set(run, {loading: true});
  try {
    const report = await api('/api/report?run=' + encodeURIComponent(run));
    state.reports.set(run, report);
    return report;
  } catch (error) {
    const failed = {error: error.message, loading: false, sections: [], withheld: [], limitations: [], evidence: {}, papers: [], metrics: {}};
    state.reports.set(run, failed);
    return failed;
  }
}

function citeLabel(evidence) {
  if (!evidence) return '证据';
  if (evidence.type === 'abstract' || !evidence.page) return `${evidence.paper_id} 摘要`;
  const suffix = evidence.type === 'table' ? ' 表格' : evidence.type === 'figure' ? ' 图' : '';
  return `${evidence.paper_id} 第${evidence.page}页${suffix}`;
}

function citeButton(report, eid) {
  const evidence = report.evidence[eid];
  const active = state.evidence?.run === report.id && state.evidence?.eid === eid;
  return h('button', {type: 'button', class: 'cite', 'aria-pressed': String(active), dataset: {eid},
    title: `${eid}：打开原文证据`, onclick: () => openEvidence(report.id, eid)},
  citeLabel(evidence));
}

function claimItem(report, claim) {
  return h('li', {class: 'claim'},
    claim.type === 'inference' ? h('span', {class: 'kind'}, '推断') : claim.type === 'proposal' ? h('span', {class: 'kind'}, '建议') : null,
    claim.statement,
    claim.evidence_ids.map((eid) => citeButton(report, eid)));
}

function reportView(report, turn) {
  if (report.error) return h('p', {class: 'form-error'}, '报告读取失败：' + report.error);
  const statusLabel = report.status === 'completed' ? ['已完成', 'good'] : report.status === 'insufficient_evidence' ? ['证据不足', 'warn'] : ['已保存', 'neutral'];
  const section = h('section', {class: 'report', 'aria-label': '调研报告', dataset: {run: report.id}});
  section.append(h('header', {class: 'report-head'},
    h('h2', {}, report.title),
    h('p', {class: 'facts'},
      h('span', {class: 'status', dataset: {tone: statusLabel[1]}}, statusLabel[0]),
      h('span', {}, `${report.metrics.citations} 条引用证据`),
      h('span', {}, `${report.metrics.papers} 篇论文`),
      h('span', {}, `${report.metrics.model_calls} 次模型调用`))));
  const body = h('div', {class: 'report-body'});
  if (!report.sections.length) body.append(h('p', {class: 'muted'}, '这一轮没有通过证据核对、可以发布的论述。下方列出了原因和未发布的论述。'));
  for (const group of report.sections) {
    body.append(h('h3', {}, group.name));
    for (const topic of group.topics) {
      if (topic.topic) body.append(h('h4', {}, topic.topic));
      body.append(h('ul', {class: 'claims'}, topic.claims.map((claim) => claimItem(report, claim))));
    }
  }
  section.append(body);
  if (report.limitations.length) {
    section.append(h('section', {class: 'report-section'}, h('h3', {}, '局限与待核实'),
      h('ul', {class: 'limitations'}, report.limitations.map((item) => h('li', {}, item)))));
  }
  if (report.withheld.length) {
    section.append(h('details', {class: 'report-section withheld'}, h('summary', {}, `未发布的论述（${report.withheld.length}）`),
      h('ul', {class: 'claims'}, report.withheld.map((claim) => h('li', {class: 'claim'}, claim.statement,
        h('span', {class: 'reason'}, `${VERDICT[claim.verdict] || '未通过证据校验'}${claim.reason ? '：' + claim.reason : ''}`))))));
  }
  const cited = report.papers.filter((paper) => paper.cited);
  if (cited.length) {
    section.append(h('section', {class: 'report-section'}, h('h3', {}, '引用的论文'),
      h('ol', {class: 'papers'}, cited.map((paper) => h('li', {},
        h('span', {class: 'paper-ref'}, paper.paper_id + ' '), paper.title,
        paper.year ? h('span', {class: 'paper-ref'}, `（${paper.year}）`) : null, ' ',
        paper.source_url ? h('a', {href: paper.source_url, target: '_blank', rel: 'noopener'}, '打开 PDF') : null,
        paper.landing_url ? [' ', h('a', {href: paper.landing_url, target: '_blank', rel: 'noopener noreferrer'}, '论文主页')] : null)))));
  }
  const isLast = turn && state.conversation?.turns.at(-1)?.job_id === turn.job_id;
  section.append(h('div', {class: 'report-actions'},
    isLast ? h('button', {type: 'button', class: 'secondary', onclick: () => $('task').focus()}, '继续追问') : null,
    !turn && report.conversation_id ? h('button', {type: 'button', class: 'secondary',
      onclick: () => openConversation(report.conversation_id)}, '打开所在会话') : null,
    h('a', {class: 'secondary', href: report.report_url, target: '_blank', rel: 'noopener'}, '打开完整报告页')));
  return section;
}

/* Evidence panel ----------------------------------------------------------------------------------------------- */

function openEvidence(run, eid) {
  state.evidence = {run, eid, preview: false};
  renderEvidence();
  refreshCitations();
}

function closeEvidence() {
  state.evidence = null;
  $('evidence').hidden = true;
  refreshCitations();
}

function refreshCitations() {
  for (const button of document.querySelectorAll('.cite')) {
    const run = button.closest('.report')?.dataset.run;
    const active = Boolean(state.evidence && run === state.evidence.run && button.dataset.eid === state.evidence.eid);
    button.setAttribute('aria-pressed', String(active));
  }
}

function renderEvidence() {
  if (!state.evidence) return closeEvidence();
  const report = state.reports.get(state.evidence.run);
  const item = report?.evidence?.[state.evidence.eid];
  const panel = $('evidence');
  panel.hidden = false;
  if (!item) {
    $('evidence-body').replaceChildren(h('p', {class: 'muted'}, '没有找到这条证据。'));
    return;
  }
  const paper = report.papers.find((row) => row.paper_id === item.paper_id);
  const kind = {fulltext: 'PDF 原文', abstract: '摘要', table: '表格单元格', figure: '视觉解读'}[item.type] || item.type;
  const card = h('article', {class: 'evidence-card'},
    h('p', {class: 'paper-name'}, `${item.paper_id}　${paper?.title || ''}`),
    h('p', {class: 'where'},
      h('span', {}, h('b', {}, item.id)),
      h('span', {}, kind),
      item.page ? h('span', {}, '第 ', h('b', {}, String(item.page)), ' 页') : null,
      item.section ? h('span', {}, item.section) : null,
      item.table ? h('span', {}, `本页表格 ${item.table.table_number}，第 ${item.table.row} 行第 ${item.table.column} 列`) : null,
      item.figure ? h('span', {}, item.figure.label) : null),
    item.figure?.image_url ? h('img', {class: 'figure-image', src: item.figure.image_url, alt: item.figure.label}) : null,
    // PDF text keeps the layout's hard line breaks; join them for reading. The stored quote is unchanged.
    h('blockquote', {class: 'quote', lang: 'en'}, item.quote.replace(/\s*\n\s*/g, ' ').trim()),
    item.type === 'figure' ? h('p', {class: 'evidence-note'}, '这是视觉模型对原图的解读，不是论文原文。') : null,
    h('div', {class: 'evidence-actions'},
      item.source_url ? h('a', {class: 'primary', href: item.source_url, target: '_blank', rel: 'noopener'}, `打开原文第 ${item.page} 页`) : null,
      item.source_url ? h('button', {type: 'button', class: 'secondary pdf-preview', onclick: () => {
        state.evidence.preview = !state.evidence.preview; renderEvidence();
      }}, state.evidence.preview ? '收起预览' : '在此预览') : null,
      item.figure?.mermaid_url ? h('a', {class: 'secondary', href: item.figure.mermaid_url, download: ''}, '下载 Mermaid') : null),
    !item.source_url && item.type === 'abstract' ? h('p', {class: 'evidence-note'}, '摘要证据没有 PDF 页码。') : null,
    state.evidence.preview && item.source_url ? h('iframe', {class: 'pdf-frame', src: item.source_url, title: `${item.paper_id} 第 ${item.page} 页`}) : null);
  const others = Object.values(report.evidence).filter((row) => row.cited);
  const list = h('section', {class: 'evidence-others'}, h('h3', {}, `本轮报告引用的证据（${others.length}）`),
    h('ul', {}, others.map((row) => h('li', {}, h('button', {type: 'button', 'aria-current': String(row.id === item.id),
      onclick: () => openEvidence(report.id, row.id)}, h('span', {}, citeLabel(row)), h('span', {class: 'snippet'}, row.quote))))));
  $('evidence-body').replaceChildren(card, list);
}

/* Composer ----------------------------------------------------------------------------------------------------- */

function updateCount() {
  const task = $('task');
  $('task-count').textContent = `${task.value.length} / 1500`;
  task.style.height = 'auto';
  task.style.height = Math.min(task.scrollHeight + 2, 220) + 'px';
}

function updateComposer() {
  const running = state.job?.status === 'running';
  const button = $('submit');
  button.disabled = state.submitting || state.uploading || running || Boolean(state.standaloneRun);
  button.textContent = state.uploading ? '正在导入 PDF' : running ? '调研进行中' : state.conversation ? '发送追问' : '开始调研';
  $('task').placeholder = state.conversation
    ? '继续追问，例如：第二篇用了目标被试的标签吗？'
    : '例如：比较这两篇论文的实验设置，重点看数据划分和被试数量。';
  const busy = $('busy-banner');
  const elsewhere = running && state.job.conversation_id !== state.conversation?.id;
  busy.hidden = !elsewhere;
  if (elsewhere) {
    busy.replaceChildren(`另一项调研正在运行：${state.job.task}　`,
      h('button', {type: 'button', class: 'link-button', onclick: () => openConversation(state.job.conversation_id)}, '查看进度'));
  }
}

async function submitQuestion(event) {
  event.preventDefault();
  if (state.submitting || state.job?.status === 'running') return;
  const question = $('task').value.trim();
  if (!question) {
    showError('form-error', '请先写下研究问题。');
    $('task').focus();
    return;
  }
  if (state.scope === 'local' && !state.selected.length) {
    showError('form-error', '「只用勾选的论文」需要至少勾选一篇 PDF。');
    return;
  }
  const body = {task: question, retrieval: $('retrieval').value, memory: $('memory').checked,
    tables: $('tables').checked, figures: $('figures').checked, paper_ids: state.selected,
    local_only: state.scope === 'local'};
  if (state.conversation) body.conversation_id = state.conversation.id;
  for (const name of ['max_search_requests', 'max_pdfs']) {
    if ($(name).value !== '') body[name] = $(name).valueAsNumber;
  }
  state.submitting = true;
  updateComposer();
  showError('form-error');
  try {
    const job = await post('/api/jobs', body);
    state.job = job;
    state.jobKey = `${job.id}:${job.attempt}`;
    state.traces.delete(job.id);
    $('task').value = '';
    updateCount();
    await openConversation(job.conversation_id, {restore: false});
    scrollToCurrentTurn();
  } catch (error) {
    showError('form-error', error.message);
  } finally {
    state.submitting = false;
    updateComposer();
  }
}

async function resumeTurn(jobId) {
  try {
    const job = await post('/api/jobs/resume', {job_id: jobId});
    state.job = job;
    state.jobKey = `${job.id}:${job.attempt}`;
    state.traces.delete(job.id);
    await pullTrace(job.id);
    await reloadConversation();
  } catch (error) {
    showError('form-error', error.message);
  }
}

/* Polling ------------------------------------------------------------------------------------------------------ */

let polling = false;
async function poll() {
  if (polling) return;
  polling = true;
  try {
    const {job} = await api('/api/state');
    const previous = state.job;
    state.job = job;
    const key = job ? `${job.id}:${job.attempt}` : null;
    if (key && key !== state.jobKey) {
      state.traces.delete(job.id);
      state.jobKey = key;
    }
    const mine = job && state.conversation && job.conversation_id === state.conversation.id;
    if (job?.status === 'running') await pullTrace(job.id);
    const finished = previous?.status === 'running' && job && job.status !== 'running' && previous.id === job.id;
    if (finished) {
      await pullTrace(job.id);
      refreshHistory();
      if (mine) {
        await reloadConversation();
        scrollToCurrentTurn();
      }
    } else if (mine && job.status === 'running') {
      const turn = state.conversation.turns.find((item) => item.job_id === job.id);
      if (turn && document.getElementById('turn-' + turn.job_id)) replaceProgress(turn);
      else await reloadConversation();
    }
    updateComposer();
  } catch {
    /* transient: keep polling */
  } finally {
    polling = false;
  }
}

/* History and settings ----------------------------------------------------------------------------------------- */

let lastFocus = null;
function openModelSettings() {
  lastFocus = document.activeElement;
  const drawer = $('settings-drawer');
  drawer.hidden = false;
  $('scrim').hidden = false;
  refreshModel();
  drawer.querySelector('[data-close]').focus();
}

function closeModelSettings() {
  $('settings-drawer').hidden = true;
  $('scrim').hidden = true;
  lastFocus?.focus();
}

async function refreshHistory() {
  try {
    state.history = await api('/api/reports');
  } catch (error) {
    $('history-list').replaceChildren(h('p', {class: 'form-error'}, error.message));
    return;
  }
  if (!state.history.length) {
    $('history-list').replaceChildren(h('p', {class: 'muted'}, '还没有报告。完成一次调研后会出现在这里。'));
    return;
  }
  $('history-list').replaceChildren(...state.history.map((report) => {
    const time = new Date(report.time);
    const status = report.status === 'completed' ? ['已完成', 'good'] : report.status === 'insufficient_evidence' ? ['证据不足', 'warn'] : ['已保存', 'neutral'];
    return h('article', {class: 'history-item'},
      h('strong', {}, report.title),
      report.task && report.task !== report.title ? h('span', {class: 'muted', style: 'font-size:13px'}, short(report.task, 90)) : null,
      h('p', {class: 'facts'}, h('span', {class: 'status', dataset: {tone: status[1]}}, status[0]),
        Number.isNaN(+time) ? null : h('span', {}, dateFormat.format(time)), h('span', {}, `${report.citations} 条引用`)),
      h('div', {class: 'history-actions'},
        report.conversation_id ? h('button', {type: 'button', class: 'link-button', onclick: () => {
          $('workflow').scrollIntoView({block: 'start'});
          openConversation(report.conversation_id);
        }}, '打开会话并追问') : h('button', {type: 'button', class: 'link-button', onclick: () => {
          $('workflow').scrollIntoView({block: 'start'});
          openStandalone(report.id);
        }}, '在工作台阅读'),
        h('a', {href: '/reports?run=' + encodeURIComponent(report.id), target: '_blank', rel: 'noopener'}, '完整报告页')));
  }));
}

async function openStandalone(run) {
  closeEvidence();
  state.conversation = null;
  state.standaloneRun = run;
  syncLocation();
  renderSources();
  renderThread();
  await ensureReport(run);
  renderThread();
}

async function refreshModel() {
  try {
    state.model = await api('/api/model');
  } catch {
    return;
  }
  const model = state.model;
  const dot = $('model-dot');
  dot.dataset.tone = model.replay ? 'good' : model.configured ? (model.probe === false ? 'bad' : 'good') : 'warn';
  const rows = model.replay
    ? [['运行方式', '离线回放（不调用模型 API）']]
    : [['文本模型', model.model || '未设置'], ['接口地址', model.api_host], ['API 密钥', model.key_set ? '已设置' : '未设置'],
      ['报告输出格式', model.report_format],
      ['超时 / 重试', model.engine ? '由 Harness 模型路由管理' : `${model.timeout_seconds} 秒 / ${model.max_retries} 次`],
      ['视觉模型', model.vision_model || '未设置（读图不可用）'], ['PDF 代理', model.pdf_proxy ? '已设置' : '未设置'],
      ['.env 文件', model.env_file ? '已找到' : '未找到']];
  if (model.engine) rows.unshift(['运行框架', model.engine]);
  $('model-summary').replaceChildren(...rows.flatMap(([label, value]) => [h('dt', {}, label), h('dd', {}, value)]));
  const warning = $('model-warning');
  warning.hidden = model.replay || model.configured;
  if (!warning.hidden) {
    const hint = model.engine
      ? '在 .env 中设置 DEEPSEEK_API_KEY，或填写 OPENAI_API_KEY、OPENAI_MODEL 和 OPENAI_BASE_URL。 '
      : '在 .env 中填写 OPENAI_API_KEY 和 OPENAI_MODEL，然后重启工作台。 ';
    warning.replaceChildren('尚未配置文本模型。' + hint,
      h('button', {type: 'button', class: 'link-button', onclick: openModelSettings}, '查看模型设置'));
  }
}

async function probeModel() {
  const button = $('probe-model');
  const result = $('probe-result');
  button.disabled = true;
  button.textContent = '正在测试…';
  result.hidden = true;
  try {
    const outcome = await post('/api/model/probe', {});
    result.dataset.tone = outcome.ok ? 'good' : 'bad';
    result.replaceChildren(outcome.ok ? '连接正常。' : '连接失败。', ' ', outcome.hint || '',
      outcome.message ? h('code', {style: 'display:block;margin-top:4px;white-space:pre-wrap;font-size:12px'}, outcome.message) : null);
    $('model-dot').dataset.tone = outcome.ok ? 'good' : 'bad';
  } catch (error) {
    result.dataset.tone = 'bad';
    result.textContent = error.message;
  } finally {
    result.hidden = false;
    button.disabled = false;
    button.textContent = '测试连接';
  }
}

/* Wiring ------------------------------------------------------------------------------------------------------- */

function wire() {
  $('composer').addEventListener('submit', submitQuestion);
  $('task').addEventListener('input', () => { updateCount(); showError('form-error'); });
  $('task').addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) $('composer').requestSubmit();
  });
  $('retrieval').addEventListener('change', (event) => { $('retrieval-hint').hidden = event.target.value !== 'hybrid'; });
  $('pdf-files').addEventListener('change', async (event) => {
    await uploadFiles(event.target.files);
    event.target.value = '';
  });
  const sources = $('sources');
  for (const name of ['dragenter', 'dragover']) {
    sources.addEventListener(name, (event) => { event.preventDefault(); $('drop-zone').classList.add('dragging'); });
  }
  sources.addEventListener('dragleave', (event) => {
    if (!sources.contains(event.relatedTarget)) $('drop-zone').classList.remove('dragging');
  });
  sources.addEventListener('drop', (event) => {
    event.preventDefault();
    $('drop-zone').classList.remove('dragging');
    uploadFiles(event.dataTransfer.files);
  });
  for (const input of document.querySelectorAll('input[name="scope"]')) {
    input.addEventListener('change', () => { state.scope = input.value; saveSelection(); renderSources(); });
  }
  $('new-conversation').addEventListener('click', () => newConversation());
  $('open-settings').addEventListener('click', openModelSettings);
  $('probe-model').addEventListener('click', probeModel);
  $('close-evidence').addEventListener('click', closeEvidence);
  $('scrim').addEventListener('click', closeModelSettings);
  $('settings-drawer').querySelector('[data-close]').addEventListener('click', closeModelSettings);
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    if (!$('scrim').hidden) closeModelSettings();
    else if (state.evidence) closeEvidence();
  });
}

async function start() {
  wire();
  updateCount();
  const params = new URLSearchParams(location.search);
  refreshHistory();
  await refreshDocuments();
  refreshModel();
  try {
    state.job = (await api('/api/state')).job;
    if (state.job) state.jobKey = `${state.job.id}:${state.job.attempt}`;
  } catch { /* poll retries */ }
  const conversation = params.get('conversation');
  const run = params.get('run');
  if (conversation) {
    await openConversation(conversation);
  } else if (run) {
    const report = await ensureReport(run);
    if (report.conversation_id) {
      await openConversation(report.conversation_id);
      const turn = state.conversation?.turns.find((item) => item.report_id === run);
      if (turn) document.getElementById('turn-' + turn.job_id)?.scrollIntoView({block: 'start'});
    } else {
      await openStandalone(run);
    }
  } else if (state.job?.status === 'running') {
    await openConversation(state.job.conversation_id);
  } else {
    newConversation(false);
  }
  setInterval(poll, 1200);
}

start();
