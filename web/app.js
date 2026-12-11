import { Galaxy, calm } from './galaxy.js';
import { makeDesk } from './desk.js';
import { makeRoom } from './room.js';
import { makeShelf } from './shelf.js';
import { ico } from './icons.js';

const $ = s => document.querySelector(s), panel = $('#panel');
// Document text is untrusted: h() only ever sets textContent, never HTML.
function h(tag, props = {}, ...kids) {
  const [name, ...cls] = tag.split('.'), e = document.createElement(name); if (cls.length) e.className = cls.join(' ');
  for (const [k, v] of Object.entries(props)) k.startsWith('on') ? e.addEventListener(k.slice(2), v) : k in e && k !== 'list' ? e[k] = v : e.setAttribute(k, v);
  e.append(...kids.flat(3).filter(x => x !== null && x !== undefined && x !== false)); return e;
}
async function api(path, body) {
  const text = body === undefined ? '' : JSON.stringify(body); let r;
  try { r = await fetch('/api/' + path, text ? { method: 'POST', keepalive: text.length < 60000, headers: { 'Content-Type': 'application/json', 'X-Madad': '1' }, body: text } : {}); } catch { throw new Error('Madad has stopped. Close this window and open Madad again.'); }
  const j = await r.json(); if (!r.ok) throw new Error(j.error || 'Something failed.'); return j;
}
const wait = ms => new Promise(r => setTimeout(r, ms)), pct = x => Math.round(x * 100) + '%';
const num = n => n.toLocaleString('en-US');
let G, S, D, N, B, view = '', demo = false, mem = [], memKnown = false, planOn = null, askRun = 0;

// Two ways to show something: a sheet of glass beside the sky, or a stage in the middle of it.
function fill(mode, kids) {
  const same = panel.dataset.mode === mode && panel.classList.contains('on'); panel.dataset.mode = mode; panel.className = same ? 'on' : '';
  const body = kids.flat(3).filter(Boolean); panel.replaceChildren(...body); panel.scrollTop = 0;
  // Everything that opens can be closed, in the same corner every time.
  if (!(mode === 'stage' && panel.querySelector('.back'))) panel.prepend(h('button.shut.noprint', { onclick: shut, ariaLabel: 'Close', title: 'Close (Esc)' }, ico('close'))); if (!same) { void panel.offsetWidth; panel.classList.add('on'); }
  document.body.classList.toggle('side', mode === 'sheet'); document.body.classList.toggle('staged', mode === 'stage'); G.shift(mode === 'sheet' && innerWidth > 760 ? 215 : 0);
}
function show(...kids) { fill('sheet', kids); }
function stage(...kids) { fill('stage', kids); }
function middle(...kids) { fill('stage', kids); panel.classList.add('mid'); }
function hide() { panel.classList.remove('on'); document.body.classList.remove('side', 'staged'); G.shift(0); }
addEventListener('resize', () => lens(lens.on));
const backTo = (text, f) => h('button.back.noprint', { onclick: f }, text);
// The lens under the dock glides to where you are.
function lens(name) {
  const dock = $('#dock'); let at = null;
  dock.querySelectorAll('button').forEach(b => { const on = b.dataset.go === name; b.toggleAttribute('aria-current', on); if (on) at = b; });
  lens.on = name; ['library', 'settings'].forEach(k => $('#' + k).toggleAttribute('aria-current', k === (name || view))); dock.classList.toggle('has', !!at); if (at) dock.querySelector('.lens').style.transform = `translateX(${at.offsetLeft}px)`;
}
const fail = e => h('p.ink', {}, /network error|failed to fetch/i.test(e.message || '') ? 'Madad has stopped. Close this window and open Madad again.' : e.message || String(e));
const working = t => h('div.work', {}, t);

async function go(name) {
  if (name === 'notebook') { const from = view; return N.open(undefined, { from }); }
  view = name; askRun++; quizKey = null; B.reset(); $('#resume').hidden = $('#sems').hidden = true; G.only(null);
  if (!S.stars && !['library', 'science', 'settings'].includes(name)) name = view = 'library';
  lens(name); document.body.classList.remove('staged'); $('#time').hidden = name !== 'remember'; document.body.classList.toggle('timed', name === 'remember'); if (name === 'ask' || name === 'organize') document.body.classList.remove('side'); G.clearHits(); G.dropLabels('group'); G.hideLabels = false;
  if (name !== 'organize') G.clearCards();
  if (name !== 'remember') { G.to('uMem', 0); G.to('uDay', 0); G.to('uPlan', 0); planOn = null; }
  await ({ explore, settings: () => N.settings(), study: () => D.today(), organize, ask, remember, science, quiz, library: B.courses })[name]();
}

// The same button that opens a place closes it again.
function toggle(name) { return view === name && name !== 'explore' ? shut() : go(name); }
// Back to the sky. Before there are any notes it is empty, so it says what to do.
function shut() {
  if (S.stars) return go('explore');
  view = ''; askRun++; lens(''); hide(); const b = $('#resume'); b.textContent = 'Add my notes'; b.hidden = false; b.onclick = () => go('library');
}
// Pressing the empty sky closes the sheet beside it, like a map.
function pressSky() { if (panel.classList.contains('on') && panel.dataset.mode === 'sheet' && !['quiz', 'organize'].includes(view) && !document.body.classList.contains('tour')) shut(); }
function leaveFor(f) { if (['settings', 'library', 'study', 'science'].includes(view)) go('explore'); f(); }

// ---------- semesters
// Choices and lists of courses, the newest semester first.
function semesters() {
  S.order = order;
  S.terms = [...new Set(S.courses.map(c => c.term || ''))];
  S.options = (sel, blank, whole) => [blank && h('option', { value: '' }, blank), ...(S.terms.length < 2 ? S.courses.map(c => h('option', { value: c.id, selected: c.id === sel }, c.name))
    : S.terms.map(t => { const mine = S.courses.filter(c => (c.term || '') === t), g = h('optgroup', {}, whole && t && mine.length > 1 ? h('option', { value: 'term:' + t, selected: sel === 'term:' + t }, `All of ${t}`) : null, mine.map(c => h('option', { value: c.id, selected: c.id === sel }, c.name))); g.label = t || 'Other courses'; return g; }))].filter(Boolean);
  S.groups = row => S.terms.length < 2 ? h('div.list', {}, S.courses.map(row)) : S.terms.map((t, i) => { const mine = S.courses.filter(c => (c.term || '') === t), d = h('details.odd.sem', {}, h('summary', {}, h('b', {}, t || 'Other courses'), h('span.small', {}, plural(mine.length, 'course'))), h('div.list', {}, mine.map(row))); d.open = S.terms.length < 3 || t === S.now; return d; });
  const bar = $('#sems'); if (S.terms.length < 2) return;
  const only = t => { S.only = t; bar.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.t === t))); G.only(t === '*' ? null : S.courses.filter(c => (c.term || '') === t).map(c => c.id)); };
  const few = S.terms.length > 5, name = t => { const n = few && /^Semester (\d+)$/.exec(t); return n ? n[1] : t || 'Other'; };
  bar.append(...[['*', 'All'], ...S.terms.map(t => [t, name(t)])].flatMap(([t, n]) => [few && t === S.terms.find(x => /^Semester/.test(x)) && h('span', {}, 'Semester'), h('button', { title: t === '*' ? 'Every semester' : t, 'aria-label': t === '*' ? 'Every semester' : t || 'Other courses', onclick: () => { only(t); G.home(1500); } }, n)].filter(Boolean)));
  [...bar.querySelectorAll('button')].forEach((b, i) => { b.dataset.t = i ? S.terms[i - 1] : '*'; });
  S.show = only; only('*');
  if (S.arranged) S.terms.filter(Boolean).forEach(t => { const C = S.courses.filter(c => c.term === t), mid = k => C.reduce((a, c) => a + c.pos[k], 0) / C.length; G.addLabel(t, [mid(0), -6, Math.max(...C.map(c => c.pos[2] + c.radius)) + 7], 'term', () => { only(t); G.home(1500); }, true); });
}

// ---------- explore
function explore() { hide(); if (S.terms?.length > 1) { $('#sems').hidden = false; S.show(S.only); } G.home(); resume(); hint(); }
// What to do next, one press away.
async function resume() {
  let t; try { t = (await api('today')).tasks[0]; } catch { return; }
  const b = $('#resume'); if (view !== 'explore' || panel.classList.contains('on') || !t) return;
  b.textContent = t.kind === 'mistakes' ? 'Fix your mistakes' : `${t.kind === 'path' ? 'Continue with' : t.kind === 'review' ? 'Bring back' : 'Start'} ${t.name}`; b.hidden = false;
  b.onclick = () => { b.hidden = true; t.kind === 'mistakes' ? (quizCourse = '', picked = new Set(), runQuiz(8, false, true)) : D.open(t.stop || t.topic, () => go('explore')); };
}
// Said once, to a student who has never opened a course.
async function hint() {
  try { if (localStorage.getItem('madad.hinted')) return; localStorage.setItem('madad.hinted', '1'); } catch { return; }
  await wait(2500); if (view === 'explore' && !panel.classList.contains('on')) N.note('Press a course to open it. Drag to look around, scroll to go closer.');
}
// Escape, and the mouse's back button, go one step out.
function up() {
  if (document.querySelector('#bar')) return N.shut(); if (document.body.classList.contains('closed') || document.body.classList.contains('tour')) return;
  if (document.body.classList.contains('desk')) return D.leave(); if (document.body.classList.contains('room')) return N.close();
  const b = panel.classList.contains('on') && panel.querySelector('.back'); if (b) return b.click();
  if (view !== 'explore' || panel.classList.contains('on')) shut();
}
const plural = (n, w) => `${num(n)} ${w}${n === 1 ? '' : 's'}`;
async function openFile(star, ev) { const b = ev.currentTarget; try { await api('open', { star }); } catch (e) { b.textContent = e.message; b.disabled = true; } }
const openButton = star => h('button.ask', { onclick: ev => openFile(star, ev) }, 'Open the original file');
function openCourse(c) {
  G.only(null); G.focusCourse(c.id); G.dropLabels('group'); G.clearHits(); B.aim(c.id); $('#resume').hidden = $('#sems').hidden = true;
  const groups = S.constellations.filter(k => k.course === c.id).sort((a, b) => b.size - a.size);
  groups.forEach(k => G.addLabel(k.name, k.pos, 'group', () => openTopic(k.id)));
  show(backTo('Sky', () => { G.dropLabels('group'); explore(); }), h('h2', {}, c.name), h('p', {}, `${plural(c.files, 'file')} in ${plural(groups.length, 'topic')}.`),
    h('div.row', {}, h('button.solid', { onclick: () => { lens('study'); view = 'study'; G.dropLabels('group'); D.way({ course: c.id, topics: [] }, () => { go('explore'); openCourse(c); }); } }, 'Study from the start'), h('button.quiet', { onclick: () => { quizCourse = c.id; picked = new Set(); go('quiz'); } }, 'Quiz'), h('button.quiet', { onclick: async () => { await go('library'); B.manage(c.id); } }, 'Files')),
    h('div.list', {}, groups.map(k => h('button', { onclick: () => openTopic(k.id) }, h('b', {}, k.name)))));
}
async function openTopic(id) {
  const k = S.constellations[id]; B.aim(k.course); $('#resume').hidden = $('#sems').hidden = true; G.fly(k.pos, 22, 1300); show(h('h2', {}, k.name), working('Reading your notes'));
  const me = ++askRun; let t; try { t = await api('topic/' + id); } catch (e) { return me === askRun && show(fail(e)); } if (me !== askRun) return;
  const src = x => h('button', { onclick: () => { G.setHits([x.star]); G.fly(G.starAt(x.star), 14, 1300); } }, `${x.file}, ${x.where}`);
  const title = h('h2', { contentEditable: 'plaintext-only', spellcheck: false, title: 'Click to rename this topic', onblur: async () => { const n = title.textContent.trim(); if (!n) title.textContent = k.name; else if (n !== k.name) try { await api('topic/' + id, { name: n }); k.name = n; } catch (e) { panel.append(fail(e)); } }, onkeydown: e => { if (e.key === 'Enter') { e.preventDefault(); title.blur(); } e.stopPropagation(); } }, t.name);
  show(backTo(t.course_name, () => openCourse(S.courses.find(c => c.id === t.course))), title,
    h('div.row.noprint', {}, h('button.solid', { onclick: () => D.open(id, () => { go('explore'); openTopic(id); }) }, 'Study'), h('button.quiet', { onclick: () => { quizCourse = t.course; picked = new Set([id]); runQuiz(8); } }, 'Quiz'), h('button.ask', { onclick: () => { title.focus(); getSelection().selectAllChildren(title); } }, 'Rename'), h('button.ask', { onclick: () => print() }, 'Print')),
    t.points.length ? [h('h3', {}, 'What your notes say'), t.points.map(p => h('div.claim', {}, p.text, src(p)))] : h('p', {}, 'This part of your notes is mostly formulas, code or short slides, so there are no full sentences to show.'),
    t.definitions.length ? [h('h3', {}, 'Words to know'), h('dl.terms', {}, t.definitions.flatMap(d => [h('dt', {}, d.term), h('dd', {}, d.text + '.')]))] : null,
    t.worked && [h('h3', {}, 'A worked problem'), h('div.claim', {}, h('span.pre', {}, t.worked.question), h('b', {}, t.worked.answer), h('span.small.pre', {}, t.worked.steps))],
    h('h3', {}, 'Where it comes from'), h('div.list', {}, t.files.map(f => h('button', { onclick: () => openStar(f.star, [k.name, () => openTopic(id)]) }, h('b', {}, f.name), h('span', {}, plural(f.passages, 'passage'))))));
}
async function openStar(i, from) {
  if (view === 'organize' || document.body.classList.contains('closed')) return; $('#resume').hidden = $('#sems').hidden = true;
  G.setHits([i]); G.fly(G.starAt(i), 18, 1300);
  const me = ++askRun;
  try { const s = await api('star/' + i); if (me !== askRun) return;
    show(from ? backTo(from[0], () => { G.clearHits(); from[1](); }) : backTo(S.constellations[s.topic]?.name || 'Sky', () => { G.clearHits(); openTopic(s.topic); }), h('p.ink.pre', {}, s.text), h('p.small', {}, `${s.course_name}, ${s.file}, ${s.where}`),
      h('div.row', {}, h('button.solid', { onclick: () => D.read(i, () => { go('explore'); openStar(i); }) }, 'Read this page'), openButton(i)));
  } catch (e) { show(fail(e)); }
}

// ---------- organize
function organize() {
  G.home();
  middle(h('h2', {}, 'Tidy a messy folder'), h('p', {}, 'Madad reads each file and works out which course it belongs to. Anything it is unsure about is left for you.'),
    h('div.row', {}, h('button.solid.big', { onclick: () => runOrganize(false) }, 'Choose a folder'), S.sample && h('button.quiet.big', { onclick: () => runOrganize(true) }, 'Try the sample')),
    h('p.small', {}, 'Files are copied, never moved or overwritten, and you can undo it.'));
}
async function runOrganize(sample) {
  middle(h('h2', {}, 'Reading your files'), h('p', {}, working('About a second for each file')));
  try {
    const p = await api('organize/plan' + (sample ? '?sample=1' : ''), {});
    if (view !== 'organize') return; if (p.cancelled) return organize();
    if (!p.items.length) return show(h('h2', {}, 'Nothing to organize'), h('p', {}, 'That folder has no readable documents. Choose another one.'), h('button.solid', { onclick: organize }, 'Back'));
    const list = h('div.list'), head = h('h2', {}, 'Sorting'); show(head, list); G.ctl.autoRotate = false; G.hideLabels = true;
    await G.scatter(p.items); await wait(calm ? 0 : 1100); G.hideLabels = false;
    const name = id => S.courses.find(c => c.id === id)?.name || id;
    await G.sortCards(it => { const w = it.action !== 'file' || !it.course; list.prepend(h('div.in' + (w ? '.wait' : ''), { title: (it.evidence || []).join(', ') }, h('b', {}, it.name), h('span', {}, w ? 'You decide' : pct(it.confidence)), h('span', {}, w ? (it.reason || 'Not sure enough') : name(it.course)))); });
    if (view !== 'organize') return;
    head.textContent = `${p.summary.filed} filed, ${p.summary.review} left for you`;
    const acts = h('div.row'); head.after(acts);
    const note = t => h('p.small', {}, t);
    acts.append(h('button.solid', { onclick: async ev => { ev.target.disabled = true;
      try { const r = await api('organize/apply', { plan_id: p.plan_id });
        acts.replaceChildren(note(`${r.done.length ?? r.done} files copied to ${p.dest_root}`), h('button.quiet', { onclick: async () => { try { const u = await api('organize/undo', { plan_id: p.plan_id }); acts.replaceChildren(note(`Undone. ${u.restored.length ?? u.restored} copies removed.`)); } catch (e) { acts.append(fail(e)); } } }, 'Undo')); } catch (e) { acts.replaceChildren(fail(e)); } } }, 'Copy into folders'),
      h('button.quiet', { onclick: organize }, 'Start over'));
  } catch (e) { show(h('h2', {}, 'Could not read that folder'), fail(e), h('button.solid', { onclick: organize }, 'Back')); }
}

// ---------- ask
const OUTSIDE = 'Who won the 2022 World Cup?';      // nobody's notes cover this, so it shows the refusal
let tries = null, thread = null, askPlace = null, askStop = null, askCourse = '', lastAsked = '';
let style = 'explain';
async function ask() {
  if (!tries) try { tries = [...await api('suggestions'), OUTSIDE]; } catch { tries = [OUTSIDE]; }
  if (view !== 'ask') return;
  G.home();
  const box = h('input.field', { placeholder: 'Ask about anything in your notes', 'aria-label': 'Your question', maxLength: 400 });
  const seg = h('div.seg', {}, [['explain', 'Explain'], ['simple', 'Simpler'], ['hint', 'A hint'], ['find', 'Just search']].map(([k, t]) => h('button', { type: 'button', 'aria-pressed': String(style === k), onclick: e => { style = k; seg.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b === e.target)); } }, t)));
  const fresh = () => { lastAsked = ''; thread = h('div.thread', {}, h('div.tries', {}, (tries || []).map(t => h('button.ask', { onclick: () => { lastAsked = ''; runAsk(t, answer); } }, t)))); return thread; };
  let answer = thread || fresh();
  const course = h('select.field', { 'aria-label': 'Course', onchange: e => askCourse = e.target.value }, S.options(askCourse, 'All courses', true));
  const form = h('form', { onsubmit: e => { e.preventDefault(); const t = box.value.trim(); if (t) { box.value = ''; runAsk(t, answer); } } }, box), opts = h('div.row.nowrap', {}, seg, course);
  // An empty page asks in the middle of the sky; an answer moves aside so you can see where it came from.
  askPlace = () => { seg.style.flex = '1'; if (answer.querySelector('.turn')) show(h('div.row.between', {}, h('h2', {}, 'Ask'), h('button.ask', { onclick: () => { askRun++; G.clearHits(); answer = fresh(); askPlace(); } }, 'Start over')), form, seg, course, answer); else middle(h('h2', {}, 'Ask your notes'), h('p', {}, 'Every sentence of the answer is checked against a page you can open.'), form, opts, answer); };
  askPlace();
  setTimeout(() => box.focus({ preventScroll: true }), 500);
}
async function runAsk(q, answer) {
  const run = ++askRun, live = () => run === askRun; let hits = [], label = h('div.work', {}, askCourse ? askCourse.startsWith('term:') ? `Searching ${askCourse.slice(5)}` : 'Searching this course' : 'Searching every course'), n = 0, said = [], mode = style, before = lastAsked;
  askStop?.abort(); const stop = askStop = new AbortController();
  const status = h('div.row.between', {}, label, h('button.ask', { onclick: () => { askRun++; stop.abort(); status.remove(); block.append(h('p.small', {}, 'Stopped.')); } }, 'Stop')); if (!/^(Why is that\?|Give an example of it)$/.test(q)) lastAsked = q;
  const heldHead = h('summary'), held = h('details.held', { hidden: true }, heldHead);
  const block = h('div.turn', {}, h('b', {}, q), status, held); answer.querySelector('.tries')?.remove(); answer.prepend(block); askPlace?.(); panel.scrollTop = 0; G.clearHits();
  const put = (...k) => status.before(...k), slow = setTimeout(() => { if (live() && /^Searching/.test(label.textContent)) label.textContent = 'Waking up. The first answer takes longer'; }, 5000);
  if (style === 'find') {
    try { const r = await api(`search?q=${encodeURIComponent(q)}&course=${encodeURIComponent(askCourse)}`); if (!live()) return; G.hideLabels = true; if (r.results.length) G.constellate(r.results.slice(0, 7).map(x => x.star));
      put(h('p.small', {}, r.results.length ? `${plural(r.results.length, 'passage')} in ${r.ms} ms` : 'Nothing found.'), ...r.results.map(x => h('div.claim', {}, x.text.slice(0, 260) + (x.text.length > 260 ? '…' : ''), h('button', { onclick: () => openStar(x.star, ['Results', () => { thread = answer; askPlace(); G.setHits(r.results.slice(0, 7).map(y => y.star)); }]) }, `${x.course_name}: ${x.file}, ${x.where}`)))); } catch (e) { put(fail(e)); }
    clearTimeout(slow); return status.remove();
  }
  try {
    const r = await fetch('/api/ask', { method: 'POST', signal: stop.signal, headers: { 'Content-Type': 'application/json', 'X-Madad': '1' }, body: JSON.stringify({ q, style: mode, course: askCourse, before }) });
    const rd = r.body.pipeThrough(new TextDecoderStream()).getReader(); let buf = '';
    for (;;) {
      const { value, done } = await rd.read(); if (!live()) return rd.cancel(); if (done) break; buf += value;
      const lines = buf.split('\n'); buf = lines.pop();
      for (const line of lines.filter(Boolean)) {
        const e = JSON.parse(line);
        if (e.type === 'sources') { hits = e.hits; if (hits.length && e.best >= .3) { G.hideLabels = true; G.constellate(hits.slice(0, 7).map(x => x.star)); label.textContent = `Found it in ${e.ms} ms. Reading your notes`; } }
        else if (e.type === 'claim') { const src = hits[e.passage ?? 0]; said.push({ text: e.text, star: src ? src.star : -1 }); label.textContent = 'Checking each sentence against your notes';
          put(h('div.claim', {}, e.text, src && h('button', { title: e.span || '', onclick: () => { G.setHits([src.star]); G.fly(G.starAt(src.star), 14, 1300); } }, `${src.file}, ${src.where}`))); }
        else if (e.type === 'held') { held.hidden = false; n++; heldHead.textContent = `${n} sentence${n > 1 ? 's' : ''} held back. Your notes don't fully support ${n > 1 ? 'them' : 'it'}.`;
          held.append(h('div', { style: 'margin-top:12px' }, h('q', {}, e.text), e.reasons?.length ? h('div', { style: 'margin-top:4px' }, e.reasons.join('. ')) : '')); }
        else if (e.type === 'hint') put(h('div.claim', {}, e.text));
        else if (e.type === 'refuse') { put(h('div.claim.no', {}, e.text)); }
        else if (e.type === 'done') put(h('p.small', {}, e.mode === 'notes' ? 'Word for word from your notes.' : `${plural(e.shown, 'sentence')} matched to your notes${e.held ? `, ${e.held} held back` : ''}.`));
        else if (e.type === 'error') put(fail({ message: e.text }));
      }
    }
  } catch (e) { if (live()) put(fail(e)); }
  clearTimeout(slow); if (!live()) return; status.remove();
  const more = t => runAsk(t, answer), box = h('div.row.acts', {}, said.length ? [h('button.ask', { onclick: async ev => { const b = ev.currentTarget; try { await api('do/answer', { q, claims: said }); b.textContent = 'Saved'; b.disabled = true; } catch (e) { N.note(e.message); } } }, 'Save'),
    h('button.ask', { onclick: async ev => { const b = ev.currentTarget; try { await navigator.clipboard.writeText(said.map(x => x.text).join('\n')); b.textContent = 'Copied'; } catch { b.textContent = 'Could not copy'; } } }, 'Copy'),
    said.some(x => x.star >= 0) && h('button.ask', { onclick: async ev => { const b = ev.currentTarget, src = said.find(x => x.star >= 0); try { await api('desk/card', { star: src.star, front: q.slice(0, 160), back: src.text.slice(0, 600) }); b.textContent = 'Card made'; b.disabled = true; } catch (e) { N.note(e.message); } } }, 'Make a card'),
    h('button.ask', { onclick: () => more('Why is that?') }, 'Why?'), h('button.ask', { onclick: () => more('Give an example of it') }, 'An example')] : null);
  block.append(box);
}

// ---------- remember
const R = (m, d) => m.s < .01 ? 0 : Math.pow(1 + 19 / 81 * (m.age + d) / m.s, -.5);
function average(list, d, course) { let a = 0, b = 0; list.forEach(m => { const c = S.constellations[m.id]; if (course && c.course !== course) return; const w = Math.sqrt(c.size); a += w * R(m, d); b += w; }); return b ? a / b : 0; }
let examCourse = '';
function setDay(d) {
  d = +d; $('#time-range').value = d; G.to('uDay', d, 260); const m = planOn ? planOn.memory : mem, shown = planOn && d < planOn.exam_days ? null : m;
  $('#time-when').textContent = d === 0 ? 'Today' : d === 1 ? 'Tomorrow' : `In ${d} days`;
  $('#time-recall').textContent = !memKnown ? 'Nothing studied yet' : planOn || demo ? pct(average(shown || mem, d, examCourse)) + ' remembered' : (n => n.length ? `${pct(average(n, d))} of what you studied` : 'Nothing studied here yet')(mem.filter(x => x.s > 0 && (!examCourse || S.constellations[x.id].course === examCourse)));
}
async function loadMemory() { mem = await api('memory?demo=' + (demo ? 1 : 0)); memKnown = mem.some(m => m.s > 0); G.setMemory(mem, 0); G.setMemory(mem, 1); }
async function remember() {
  document.body.classList.remove('staged'); document.body.classList.add('side'); G.home(); planOn = null; G.to('uPlan', 0, 400);
  try { await loadMemory(); } catch (e) { return show(fail(e)); }
  if (view !== 'remember') return; G.to('uMem', 1, 1600); setDay(0);
  const days = h('input.field', { type: 'number', min: 1, max: 60, value: 14, 'aria-label': 'Days until the exam' }), mins = h('input.field', { type: 'number', min: 8, max: 240, step: 8, value: 40, 'aria-label': 'Minutes a day' });
  const course = h('select.field', { 'aria-label': 'Course', onchange: e => { examCourse = e.target.value; examCourse ? G.focusCourse(examCourse) : G.home(); setDay($('#time-range').value); } }, S.options(examCourse, 'All courses'));
  show(h('h2', {}, 'What you will remember'), h('p', {}, 'White stars are fresh. Amber ones are fading. Drag the slider to see exam day.'),
    h('div.row.between', {}, h('span.tag', {}, demo ? 'A sample learner, not you' : 'Your own history'), h('button.ask', { onclick: () => { demo = !demo; remember(); } }, demo ? 'Back to my history' : 'See a sample learner')),
    !demo && !memKnown && h('p.ink', {}, 'Answer a quiz or review a few cards, and your own stars will begin to glow.'),
    course, h('div.row.wide', {}, h('label.small', {}, 'Days to exam', days), h('label.small', {}, 'Minutes a day', mins)),
    h('div.row', {}, h('button.solid', { onclick: () => makePlan(+days.value || 14, +mins.value || 40) }, 'Make my plan'), h('button.quiet', { onclick: review }, demo ? 'Review now' : 'Review my cards')),
    h('p.small', {}, h('a', { href: '/api/flashcards.txt', download: 'madad-flashcards.txt' }, 'Save my flashcards for Anki or Quizlet')));
}
async function makePlan(days, minutes) {
  try {
    const p = await api(`plan?days=${days}&minutes=${minutes}&course=${encodeURIComponent(examCourse)}&demo=${demo ? 1 : 0}`);
    if (view !== 'remember') return; days = p.exam_days;
    setDay(days); await wait(calm ? 0 : 900);
    // The plan is drawn as it will look on exam day.
    planOn = p; const merged = mem.map(m => p.memory.find(x => x.id === m.id) || m); planOn.memory = merged;
    G.setMemory(merged, 1); G.to('uPlan', 1, 2600); setDay(days);
    const rows = [['nothing', 'Do nothing'], ['in_order', 'Same minutes, in course order'], ['cram', 'Same minutes, last 3 days'], ['madad', 'This plan']], top = Math.max(...rows.map(([k]) => p.recall[k]));
    const first = p.schedule.slice(0, 5).filter(d => d.items.length);
    show(h('h2', {}, `From ${pct(p.recall.nothing)} to ${pct(p.recall.madad)} by exam day`), h('p', {}, `What you would still remember on exam day, from ${p.reviews} short reviews over ${days} days.`),
      h('div.bars', {}, rows.map(([k, t]) => h('div.bar' + (p.recall[k] === top ? '.best' : ''), { style: `--w:${p.recall[k] * 100}%` }, h('span', {}, t), h('span', {}, pct(p.recall[k])), h('i')))),
      h('div.row', {}, h('button.solid', { onclick: review }, 'Start today'), h('button.quiet', { onclick: ev => { const on = G.planShown = !G.planShown; G.to('uPlan', on ? 0 : 1, 1200); ev.target.textContent = on ? 'Show with the plan' : 'Show without the plan'; } }, 'Show without the plan')),
      h('div.list', {}, first.map(d => h('div', {}, h('b', {}, d.items.map(i => S.constellations[i].name).join(', ')), h('span', {}, d.day === 0 ? 'Today' : `Day ${d.day + 1}`)))),
      h('p.small', {}, 'A forecast from the FSRS memory model, assuming each review goes well. It is not a measured result.'));
    G.planShown = false;
  } catch (e) { show(fail(e), h('button.solid', { onclick: remember }, 'Back')); }
}
async function review() {
  if (!demo) return N.open('cards', { review: true, course: examCourse, from: 'remember' });
  let cards; show(working('Finding what you are closest to forgetting'));
  try { cards = await api(`due?course=${encodeURIComponent(examCourse)}&demo=${demo ? 1 : 0}`); } catch (e) { return show(fail(e)); }
  planOn = null; G.to('uPlan', 0, 600); setDay(0);
  if (!cards.length) return show(h('h2', {}, 'No cards yet'), h('p', {}, 'Madad found no clear definitions in this course. Choose another course.'), h('button.solid', { onclick: remember }, 'Back'));
  let i = 0;
  const next = () => {
    if (view !== 'remember') return;
    if (i >= cards.length) { G.clearHits(); G.home(); return show(h('h2', {}, 'All reviewed'), h('p', {}, `${plural(cards.length, 'card')}. Those stars are bright again.`), h('button.solid', { onclick: remember }, 'Finish')); }
    const c = cards[i++]; G.focusCourse(c.course); G.setHits([c.star]); G.fly(S.constellations[c.constellation].pos, 26);
    const flip = h('div.flip'), grades = h('div.row.wide', { hidden: true }), src = `${c.file}, ${c.where}`;
    const card = h('button', { 'aria-label': 'Turn the card', onclick: () => { flip.classList.toggle('over'); grades.hidden = false; },
      onpointermove: e => { const b = flip.getBoundingClientRect(); card.style.setProperty('--ry', ((e.clientX - b.left) / b.width - .5) * 14 + 'deg'); card.style.setProperty('--rx', (.5 - (e.clientY - b.top) / b.height) * 12 + 'deg'); }, onpointerleave: () => { card.style.setProperty('--ry', '0deg'); card.style.setProperty('--rx', '0deg'); } },
      h('span.face', {}, h('strong', {}, c.front), h('span.small', {}, `${c.course_name}. Say it, then turn the card.`)), h('span.face.back', {}, h('em', {}, c.back), h('span.small', {}, src)));
    flip.append(card);
    [['Forgot', 1], ['Hard', 2], ['Good', 3], ['Easy', 4]].forEach(([t, g]) => grades.append(h('button.quiet', { onclick: async () => {
      try { const m = await api('review', { constellation: c.constellation, grade: g, demo }); mem = mem.map(x => x.id === m.id ? { ...x, ...m } : x); memKnown = true; G.setMemory(mem, 0); setDay(0); await wait(calm ? 0 : 650); next(); } catch (e) { panel.append(fail(e)); } } }, t)));
    show(h('div.row.between', {}, h('h3', {}, c.name), h('span.small', {}, `${i} of ${cards.length}`)), flip, grades);
  };
  next();
}

// ---------- quiz, topic by topic
let quizKey = null, quizCourse = '', picked = new Set(), quizSize = 8;
async function quiz() {
  document.body.classList.add('side'); quizCourse ? G.focusCourse(quizCourse) : G.home();
  let P; try { P = await api('progress?course=' + encodeURIComponent(quizCourse)); } catch (e) { return show(fail(e)); }
  if (view !== 'quiz') return;
  const names = new Map(P.topics.map(t => [t.id, t.name])); names.forEach((n, id) => { S.constellations[id].name = n; });
  picked = new Set([...picked].filter(id => names.has(id)));
  const start = h('button.solid', { onclick: () => runQuiz(quizSize) }), exam = h('button.quiet', { onclick: () => runQuiz(Math.max(quizSize, 10), true) }, 'Exam'), sheet = h('button.ask', { onclick: () => printQuiz(quizSize) }, 'Print as a paper');
  const label = () => { start.textContent = picked.size ? `Start ${plural(picked.size, 'topic')}` : 'Start with the weakest'; };
  const size = h('div.seg', { role: 'group', 'aria-label': 'Number of questions' }, [5, 8, 15, 25].map(n => h('button', { 'aria-pressed': String(quizSize === n), onclick: e => { quizSize = n; size.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b === e.target)); } }, n)));
  const tick = t => { const box = h('input', { type: 'checkbox', checked: picked.has(t.id), onchange: e => { e.target.checked ? picked.add(t.id) : picked.delete(t.id); label(); if (e.target.checked) G.fly(S.constellations[t.id].pos, 26, 1200); } });
    const score = t.recent === null ? 'New' : pct(t.recent);
    return h('label.topic', {}, box, h('span', {}, t.name), h('span.small' + (t.recent !== null && t.recent < .6 ? '.weak' : ''), {}, score), h('i', { style: `--w:${t.recent === null ? 0 : t.recent * 100}%` })); };
  const line = P.asked ? `${P.right} of ${P.asked} right so far${P.streak > 1 ? `, ${P.streak} days in a row` : ''}.` : 'Every question comes from your own notes, or is worked out exactly.';
  const rows = quizCourse ? P.topics.slice().sort((a, b) => (a.recent ?? 2) - (b.recent ?? 2) || b.size - a.size) : [];
  show(quizCourse && backTo('All courses', () => { quizCourse = ''; picked = new Set(); quiz(); }), h('h2', {}, quizCourse ? S.courses.find(c => c.id === quizCourse).name : 'Quiz'), h('p', {}, line),
    quizCourse ? h('div.topics', {}, rows.map(tick)) : S.groups(c => { const ts = P.topics.filter(t => t.course === c.id), asked = ts.reduce((a, t) => a + t.asked, 0), right = ts.reduce((a, t) => a + t.right, 0); return h('button', { onclick: () => { quizCourse = c.id; picked = new Set(); quiz(); } }, h('b', {}, c.name), h('span', {}, asked ? pct(right / asked) : plural(ts.length, 'topic'))); }),
    h('div.sticky', {}, size, h('div.row', {}, start, exam), h('div.row.acts', {}, quizCourse ? sheet : null, P.mistakes ? h('button.ask', { onclick: () => runQuiz(quizSize, false, true) }, `Fix ${plural(P.mistakes, 'mistake')}`) : null)));
  label();
}
// A quiz on paper, with the answers on their own page.
async function printQuiz(n) {
  show(h('h2', {}, 'Writing your paper'), working('Choosing the questions'));
  try {
    const qs = await api(`quiz?n=${n}&course=${encodeURIComponent(quizCourse)}&topics=${[...picked].join()}`); if (view !== 'quiz') return;
    if (!qs.length) throw new Error('Madad found nothing here it could ask fairly.');
    const key = await api('do/answer-key', { ids: qs.map(q => q.id) }), l = 'ABCDEF';
    show(h('div.row.noprint', {}, h('button.solid', { onclick: () => print() }, 'Print or save as PDF'), h('button.quiet', { onclick: quiz }, 'Back')), h('h2', {}, S.courses.find(c => c.id === quizCourse)?.name || 'Quiz'),
      h('ol.sheet-q', {}, qs.map(q => h('li', {}, h('span.pre', {}, q.question), (q.options || []).map((o, i) => h('div', {}, `${l[i]}. ${o}`))))), h('div.key', {}, h('h3', {}, 'Answers'), h('ol.sheet-q', {}, key.map((a, i) => { const o = (qs[i].options || []).indexOf(a); return h('li', {}, o >= 0 ? `${l[o]}. ${a}` : a); }))));
  } catch (e) { show(fail(e), h('button.solid', { onclick: quiz }, 'Back')); }
}
async function runQuiz(n, exam = false, mistakes = false) {
  view = 'quiz'; lens('quiz');
  middle(h('h2', {}, mistakes ? 'Finding your mistakes' : 'Choosing your questions'), h('p', {}, working('Checking each one against your notes'))); let qs;
  try { qs = await api(`quiz?n=${n}&course=${encodeURIComponent(quizCourse)}&topics=${[...picked].join()}&mistakes=${mistakes ? 1 : 0}`); } catch (e) { return show(fail(e), h('button.solid', { onclick: quiz }, 'Back')); }
  if (view !== 'quiz') return;
  if (!qs.length) return show(h('h2', {}, mistakes ? 'No mistakes left' : 'No questions here yet'), h('p', {}, mistakes ? 'You have answered everything correctly since.' : 'Madad found nothing in this topic it could ask fairly. Choose another topic.'), h('button.solid', { onclick: quiz }, 'Back'));
  let i = 0, right = 0, over = false; const limit = qs.length * 75, later = new Set(), clock = h('span.small.clock'), wrong = [], t0 = Date.now(), score = new Map(), done = new Set();
  if (exam) { const t = setInterval(() => { if (view !== 'quiz' || over || !clock.isConnected && i) return clearInterval(t); const left = limit - Math.round((Date.now() - t0) / 1000); clock.textContent = `${Math.floor(Math.max(0, left) / 60)}:${String(Math.max(0, left) % 60).padStart(2, '0')}`; if (left <= 0) { clearInterval(t); end(); } }, 500); }
  const end = () => { if (over) return; over = true; quizKey = null; for (const q of qs) if (!done.has(q.id)) { const t = score.get(q.topic) || { id: q.topic, name: q.topic_name, right: 0, all: 0 }; t.all++; score.set(q.topic, t); } G.clearHits(); G.home(); const secs = Math.round((Date.now() - t0) / 1000);
    const byTopic = [...score.values()].sort((a, b) => a.right / a.all - b.right / b.all);
    const weak = byTopic.filter(t => t.right < t.all).map(t => t.id);
    const result = () => { view = 'quiz'; G.clearHits(); G.home(); stage(h('h2', {}, `${right} of ${qs.length} right`), h('p', {}, `${right === qs.length ? 'All correct' : weak.length ? `Start with ${byTopic[0].name}` : ''}. It took ${secs < 60 ? secs + ' seconds' : plural(Math.round(secs / 60), 'minute')}.`),
      h('div.bars', {}, byTopic.map(t => h('div.bar' + (t.right === t.all ? '.best' : ''), { style: `--w:${100 * t.right / t.all}%` }, h('span', {}, t.name), h('span', {}, `${t.right} of ${t.all}`), h('i')))),
      h('div.row', {}, weak.length ? h('button.solid', { onclick: () => { picked = new Set(weak); const cs = new Set(weak.map(t => S.constellations[t].course)); quizCourse = cs.size === 1 ? [...cs][0] : ''; runQuiz(n); } }, 'Practise the weak ones') : h('button.solid', { onclick: () => runQuiz(n, exam) }, 'Another'), h('button.quiet', { onclick: quiz }, 'Done')),
      wrong.length ? h('h3', {}, 'Look at these again') : null,
      wrong.map(w => h('div.claim', {}, h('span.pre', {}, w.q.replace(/^Fill in the blank\.\s+/, '')), h('span.small', {}, `You chose ${w.given}`), h('b', {}, w.answer), w.star >= 0 ? h('button', { onclick: () => openStar(w.star, ['Your result', result]) }, 'See it in your notes') : null))); }; result(); };
  const next = () => {
    if (view !== 'quiz' || over) return; if (i >= qs.length) return qs.length ? end() : quiz();
    const q = qs[i++], out = h('div', { style: 'display:grid;gap:16px' }), opts = h('div.opts'); let busy = false;
    const send = async (answer, btn) => {
      if (busy) return; busy = true; btn?.classList.add('picked');
      try {
        const r = await api('quiz/answer', { id: q.id, answer }); if (view !== 'quiz') return;
        if (over) return; done.add(q.id); quizKey = () => { }; if (r.correct) right++; else wrong.push({ q: q.question, answer: r.answer, given: answer, star: r.star });
        const t = score.get(q.topic) || { id: q.topic, name: q.topic_name, right: 0, all: 0 }; t.all++; t.right += r.correct; score.set(q.topic, t);
        if (exam) return next();
        opts.querySelectorAll('button').forEach(b => { b.disabled = true; if (b.textContent === r.answer) b.classList.add('right'); else if (b === btn) b.classList.add('wrong'); });
        if (r.star >= 0) { G.hideLabels = true; G.constellate([r.star]); }
        out.replaceChildren(h('h3', {}, r.correct ? 'Correct' : r.misconception ? 'Not quite: ' + r.misconception : `The answer is ${r.answer}`), r.explanation && h('p.pre', {}, r.explanation), r.evidence && h('div.claim', {}, r.evidence, r.file && (r.star >= 0 ? h('button', { onclick: ev => openFile(r.star, ev) }, `${r.file}, ${r.where}`) : h('span.small', {}, `${r.file}, ${r.where}`))), h('button.solid', { onclick: next }, i < qs.length ? 'Next' : 'See result'));
        out.lastElementChild.focus({ preventScroll: true });
      } catch (e) { busy = false; out.replaceChildren(fail(e)); }
    };
    const body = q.options?.length ? opts : h('form', { onsubmit: e => { e.preventDefault(); const v = e.target.elements[0].value.trim(); if (v) send(v); } }, h('input.field', { placeholder: 'Your answer', 'aria-label': 'Your answer', maxLength: 300 }));
    (q.options || []).forEach(o => opts.append(h('button', { onclick: e => send(o, e.currentTarget) }, o)));
    quizKey = q.options?.length ? k => opts.children[k - 1]?.click() : () => { };
    G.clearHits(); G.hideLabels = false;
    stage(h('div.row.between', {}, backTo('Leave', () => { over = true; quiz(); }), h('span.small', { style: 'flex:1 1 0' }, q.topic_name), exam && clock, h('span.small', { style: 'flex:none' }, `${i} of ${qs.length}`)), h('div.meter', { style: `--w:${100 * (i - 1) / qs.length}%` }, h('i')), h('h3.q.pre', {}, q.question.replace(/^Fill in the blank\.\s+/, '')), body, out, h('div.row.acts', {}, i < qs.length && !done.has(q.id) && !later.has(q.id) && h('button.ask', { onclick: () => { if (busy || done.has(q.id)) return; later.add(q.id); qs.push(...qs.splice(--i, 1)); next(); } }, 'Come back to this'), h('button.ask', { onclick: async () => { try { await api('do/flag', { id: q.id }); N.note('You will not see that question again.'); if (!done.has(q.id)) { qs.splice(--i, 1); next(); } } catch (e) { N.note(e.message); } } }, 'This question is bad')), q.kind === 'computed' ? h('span.tag', {}, 'Worked out exactly') : q.unchecked && h('span.tag', {}, 'Taken straight from your notes'));
  };
  next();
}

// ---------- the science
function facts(o, skip = []) { return Object.entries(o).filter(([k, v]) => !skip.includes(k) && (typeof v === 'number' || typeof v === 'string') && String(v).length < 40).slice(0, 9).flatMap(([k, v]) => [h('dt', {}, k.replace(/_/g, ' ')), h('dd', {}, typeof v === 'number' ? (v > 0 && v < 1 ? v.toFixed(3) : num(v)) : v)]); }
async function science() {
  hide(); G.home();
  try {
    S.models = (await api('state')).models; const m = S.models; if (view !== 'science') return;
    const sec = (t, p, dl) => h('div.sci', {}, h('h3', {}, t), h('p.small', {}, p), dl && h('dl', {}, dl));
    const flat = o => { const r = {}; (function w(x, pre) { for (const [k, v] of Object.entries(x || {})) v && typeof v === 'object' && !Array.isArray(v) ? w(v, pre + k + ' ') : r[pre + k] = v; })(o, ''); return r; };
    show(backTo('Settings', () => go('settings')), h('h2', {}, 'How Madad works'),
      sec('The sky', 'Each star is one passage, placed by a 384-number meaning vector, PCA and k-means, both written from scratch.', facts({ stars: S.stars, courses: S.courses.length, constellations: S.constellations.length })),
      sec('Sorter', 'Learns your courses in about a second, from the passages you already have, and leaves anything that is not course work alone. These numbers were measured on our own test files.', m.organizer?.ready === false ? null : facts(flat(m.organizer))),
      sec('Proof Gate', 'A strict local judge and a number check. A tutor sentence it cannot support is held back. Measured on our own test sentences.', m.proof?.ready === false ? null : facts(flat(m.proof))),
      sec('Tutor', 'Qwen2.5 1.5B, pretrained by Alibaba, running on this laptop without internet.', null),
      sec('Memory', 'The FSRS-4.5 forgetting curve, computed for every star, every frame, on the graphics chip.', null),
      sec('Search', 'A C++ engine written from scratch: inverted index, BM25, KD-tree, LSH and HNSW.', null),
      sec('Questions', 'Blanks are cut from your own sentences, and the local model must be able to solve each one before you see it. Maths answers are computed exactly.', null));
  } catch (e) { show(fail(e)); }
}

// ---------- the self-running demo: press T
async function tour() {
  thread = null;
  document.body.classList.add('tour'); let stop = false; const quit = e => { if (e.key === 'Escape') { stop = true; $('#caption').classList.remove('on'); document.body.classList.remove('tour'); removeEventListener('keydown', quit); } }; addEventListener('keydown', quit);
  const say = async (t, ms) => { if (stop) return; const c = $('#caption'); c.classList.remove('on'); await wait(500); c.textContent = t; c.classList.add('on'); await wait(ms); };
  const step = async f => { if (!stop) await f(); };
  await step(() => go('explore')); G.ctl.autoRotate = true;
  await say(`${S.courses.length} courses, in one sky.`, 5000);
  await step(() => go('organize')); await say('Give it the mess.', 1600); $('#caption').classList.remove('on'); if (S.sample) { await step(() => runOrganize(true)); await say('It knows where everything goes.', 4000); }
  await step(() => go('ask')); await say('Ask it anything.', 1800); $('#caption').classList.remove('on');
  const a = panel.lastElementChild; style = 'explain'; await step(() => runAsk(tries[0], a)); await say('Every sentence, traced to a page.', 4500);
  await step(() => runAsk(OUTSIDE, a)); await say('And when it doesn\'t know, it says so.', 4000);
  demo = true; await step(() => go('remember')); await say('This is a sample memory today.', 3500);
  for (let d = 0; d <= 30 && !stop; d++) { setDay(d); await wait(130); } await say('And the same memory in 30 days.', 4000); $('#caption').classList.remove('on');
  await step(() => makePlan(14, 40)); await wait(stop ? 0 : 6500); hide(); await say('Madad. Nothing you learn goes dark.', 6000);
  demo = false; if (!stop) quit({ key: 'Escape' });
}

// ---------- start
const order = t => { const n = +((t || '').match(/\d+/) || [0])[0], s = /^Fall/.test(t) ? .5 : /^Summer/.test(t) ? .3 : 0; return (t || '').startsWith('Semester') ? 1e5 + n : n + s; };
async function start() {
  try {
    const [state, stars] = await Promise.all([api('state'), fetch('/api/stars').then(r => r.arrayBuffer())]); S = state; document.body.classList.toggle('empty', !S.stars);
    S.courses.sort((a, b) => (b.term === S.now) - (a.term === S.now) || order(b.term) - order(a.term)); G = new Galaxy($('#sky'), S, stars); D = makeDesk({ h, api, here: () => view, state: () => S, G, show, fail, working, go, startMistakes: () => { quizCourse = ''; picked = new Set(); runQuiz(8, false, true); }, extra: () => N.deadlines() });
    const askWith = k => t => { style = k; thread = null; go('ask').then(() => runAsk(t, panel.lastElementChild)); };
    N = makeRoom({ ico, h, api, state: () => S, G, D, show, fail, go, openTopic, openCourse, askThis: askWith('explain'), findThis: askWith('find'), manageFiles: async c => { await go('library'); if (c) B.manage(c); }, print: () => print() });
    B = makeShelf({ h, api, state: () => S, G, desk: () => D, show, stage, middle, fail, go, here: () => view, note: N.note, backTo, plural, num, openTopic, openCourse });
    B.onLeave(f => document.body.classList.contains('desk') ? D.leave(f) : document.body.classList.contains('room') ? N.close(f) : f()); window.madad = { G, go, desk: D, room: N, shelf: B };
    semesters(); S.courses.forEach(c => G.addLabel(c.name, [c.pos[0], c.pos[1] + c.radius * .9, c.pos[2]], 'course', () => { if (!['quiz', 'organize'].includes(view)) leaveFor(() => openCourse(c)); }));
    G.onStar = i => { if (!['quiz', 'organize'].includes(view) && !document.body.classList.contains('closed')) leaveFor(() => openStar(i)); }; G.onEmpty = pressSky;
    if (!S.stars) { $('#open h1').innerHTML = 'Your whole degree,<br>in one sky.'; $('#open-sub').textContent = 'Add your notes, and Madad turns them into a sky you can search, question and remember. Nothing goes online.'; $('#enter').textContent = 'Add my notes'; }
    else $('#open-sub').textContent = `${S.courses.length} courses and ${num(S.stars)} passages, waiting to be put in order. Nothing leaves this laptop.`;
    const enter = $('#enter'); enter.classList.add('big'); enter.disabled = false;
    const from = location.search;
    enter.onclick = async () => { enter.disabled = true; document.body.classList.remove('closed'); let L = null; if (from) L = await api('library').catch(() => null);
      await G.intro(); if (view) return; if (from === '?born=courses') return go('library'); await go(S.stars ? 'explore' : 'library');
      if (L?.job.status === 'done' && L.result?.news) B.report(L.result); else if (L?.job.status === 'running') B.pulse(); };
    api('library').then(L => { if (L.job.status === 'running') B.pulse(); }, () => { });
    history.pushState(0, ''); addEventListener('popstate', () => { history.pushState(0, ''); up(); });
    if (from.startsWith('?born')) { history.replaceState(0, '', '/'); enter.click(); } else enter.focus();
    $('#brand').onclick = shut; $('#library').onclick = () => toggle('library'); $('#settings').onclick = () => toggle('settings'); $('#find').onclick = () => N.palette();
    document.querySelectorAll('#dock button').forEach(b => { b.prepend(ico({ explore: 'sky' }[b.dataset.go] || b.dataset.go)); b.onclick = () => toggle(b.dataset.go); });
    $('#find').prepend(ico('search')); $('#library').append(ico('courses')); $('#settings').append(ico('settings'));
    $('#time-range').oninput = e => setDay(e.target.value);
    addEventListener('keydown', e => { if (e.key === 'Escape' && !e.defaultPrevented && !['desk', 'room', 'tour', 'closed'].some(c => document.body.classList.contains(c)) && !document.querySelector('#bar')) { if (/INPUT|SELECT|TEXTAREA/.test(e.target.tagName) || e.target.isContentEditable) return e.target.blur(); return up(); } if (document.body.classList.contains('closed') || document.body.classList.contains('desk') || document.body.classList.contains('room') || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName) || e.target.isContentEditable || e.ctrlKey || e.metaKey || e.altKey) return; if (view === 'quiz' && quizKey && '123456'.includes(e.key)) return quizKey(+e.key); const k = { 1: 'explore', 2: 'study', 3: 'ask', 4: 'quiz', 5: 'remember', 6: 'notebook' }[e.key]; if (k) toggle(k); else if (e.key.toLowerCase() === 't') tour(); else if (e.key === '/') { e.preventDefault(); go('ask'); } });
  } catch (e) { $('#open-sub').textContent = 'Madad could not start: ' + e.message; }
}
start();
