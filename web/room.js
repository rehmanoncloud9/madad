// The notebook room, the command bar and the settings. Shows what the server
// decides; keeps no logic of its own. Document text only ever becomes text.
export function makeRoom({ h, api, state, G, D, show, fail, go, openTopic, openCourse, askThis, findThis, quizOn, manageFiles, print: printIt, ico }) {
  const plural = (n, w) => `${n.toLocaleString('en-US')} ${w}${n === 1 ? '' : 's'}`, pct = x => Math.round(x * 100) + '%';
  const day = t => new Date(t * 1000).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' });
  const keep = (k, d) => { try { return JSON.parse(localStorage.getItem('madad.' + k)) ?? d; } catch { return d; } };
  const put = (k, v) => { try { localStorage.setItem('madad.' + k, JSON.stringify(v)); } catch { /* not kept */ } };
  const TABS = [['notes', 'Notes'], ['cards', 'Cards'], ['files', 'Files'], ['papers', 'Past papers'], ['revise', 'Revision sheet'], ['progress', 'Progress']];
  const root = h('section', { id: 'room', hidden: true, 'aria-label': 'Notebook' }); document.body.append(root);
  let tab = 'notes', course = '', run = 0, main, keyed = null, back = 'explore', ticking;
  const note = (text, act, stay) => { const t = h('div.toast', { role: 'status' }, text, act); document.querySelectorAll('.toast').forEach(x => x.remove()); document.body.append(t); if (!stay) setTimeout(() => t.remove(), act ? 9000 : 5000); else t.append(h('button.ask', { 'aria-label': 'Close', onclick: () => t.remove() }, '\u00d7')); };
  const oops = e => note(e.message || String(e));
  const act = (name, body) => api('do/' + name, body);

  // ---------- the room
  function open(which = tab, opts = {}) {
    if (root.hidden) { back = opts.from || 'explore'; }
    tab = which; if ('course' in opts) course = opts.course;
    root.hidden = false; document.body.classList.add('room'); setTimeout(() => { if (!root.hidden) G.rest(); }, 600); paint(opts);
  }
  function close(then) {
    run++; clearInterval(ticking); keyed = null; saveAll(); root.hidden = true; root.replaceChildren(); document.body.classList.remove('room'); G.wake();
    if (typeof then === 'function') then(); else go(back === 'notebook' ? 'explore' : back);
  }
  function paint(opts = {}) {
    run++; clearInterval(ticking); keyed = null; saveAll();
    const pick = h('select.field', { 'aria-label': 'Course', onchange: e => { course = e.target.value; paint(); } }, state().options(course, 'All courses'));
    main = h('main');
    root.replaceChildren(h('aside.noprint', {}, h('div.row.between', {}, h('b', {}, 'Notebook'), h('button.round', { onclick: close, title: 'Close', 'aria-label': 'Close' }, ico('close'))), h('nav', { 'aria-label': 'Notebook' }, TABS.map(([k, t]) => h('button', { 'aria-current': k === tab ? 'page' : 'false', onclick: () => { tab = k; paint(); } }, ico(k), t)))), h('div.page-body', {}, h('div.page-head.noprint', {}, h('h1', {}, TABS.find(t => t[0] === tab)[1]), tab !== 'progress' && pick), main));
    main.append(h('div.work', {}, 'Opening')); const me = run;
    const put_ = (...k) => { if (me === run) main.replaceChildren(...k.flat(3).filter(Boolean)); };
    ({ notes, cards, files, papers, revise, progress })[tab](put_, opts, () => me === run).catch(e => put_(h('h2', {}, 'That did not work'), fail(e), h('button.solid', { onclick: () => paint() }, 'Try again')));
  }
  const read = star => { const at = tab; close(() => D.read(star, () => open(at))); };
  const study = topic => { const at = tab; close(() => D.open(topic, () => open(at))); };
  const page = (star, text) => star >= 0 ? h('button.link', { onclick: () => read(star) }, text) : h('span.small', {}, text);
  const search = (place, draw) => { const b = h('input.field', { type: 'search', placeholder: place, 'aria-label': place, oninput: () => draw(b.value.trim().toLowerCase()) }); return b; };
  const empty = (t, p, ...b) => h('div.empty', {}, h('h2', {}, t), h('p', {}, p), h('div.row', {}, b));

  // ---------- notes, highlights, saved answers
  const unsaved = new Map();
  function saveAll() { unsaved.forEach((text, key) => act('note', { key, text }).catch(e => oops({ message: 'Not saved: ' + e.message }))); unsaved.clear(); }
  async function notes(put_) {
    const e = await api('notebook?course=' + encodeURIComponent(course));
    if (!e.notes.length && !e.marks.length && !e.answers.length) return put_(empty('No notes yet', 'What you write, highlight or save while studying is kept here, ready to search, edit and print.', h('button.solid', { onclick: () => close(() => go('study')) }, 'Start studying'), h('button.quiet', { onclick: () => close(() => go('ask')) }, 'Ask a question')));
    const body = h('div.stack'), q = '?course=' + encodeURIComponent(course);
    const draw = w => {
      const has = (...t) => t.join(' ').toLowerCase().includes(w), n = e.notes.filter(x => has(x.name, x.text)), m = e.marks.filter(x => has(x.quote, x.file)), a = e.answers.filter(x => has(x.q, ...x.claims.map(c => c.text)));
      body.replaceChildren(...[
        n.length && h('section', {}, h('h3', {}, 'Notes'), n.map(x => { const t = h('textarea', { value: x.text, 'aria-label': 'Notes on ' + x.name, oninput: () => { x.text = t.value; unsaved.set(x.key, t.value); clearTimeout(t.timer); t.timer = setTimeout(saveAll, 700); fit(t); } }); setTimeout(() => fit(t)); return h('div.item', {}, h('div.row.between', {}, x.topic === null ? h('b', {}, x.name) : h('button.link.strong', { onclick: () => study(x.topic) }, x.name), h('span.small', {}, x.course_name)), t); })),
        m.length && h('section', {}, h('h3', {}, 'Highlights'), m.map(x => h('div.item', {}, h('p.ink', {}, h('mark', {}, x.quote)), h('div.row.between', {}, page(x.star, x.star < 0 ? 'The page is no longer in Madad' : `${x.file}, ${x.where}`), h('button.ask.noprint', { onclick: async () => { try { await act('unmark', x); e.marks.splice(e.marks.indexOf(x), 1); draw(w); } catch (z) { oops(z); } } }, 'Remove'))))),
        a.length && h('section', {}, h('h3', {}, 'Saved answers'), a.map(x => h('div.item', {}, h('b', {}, x.q), x.claims.map(c => h('div.claim', {}, c.text, c.file && page(c.star, `${c.file}, ${c.where}`))), h('button.ask.noprint', { onclick: async () => { try { await act('drop-answer', { id: x.id }); e.answers.splice(e.answers.indexOf(x), 1); draw(w); } catch (z) { oops(z); } } }, 'Remove')))),
        !n.length && !m.length && !a.length && h('p', {}, 'Nothing matches that.')].filter(Boolean));
    };
    put_(h('div.row.between.noprint', {}, search('Search your notebook', draw), h('div.row', {}, h('a.quiet', { href: '/api/notebook.docx' + q, download: '' }, 'Save as Word'), h('a.quiet', { href: '/api/notebook.md' + q, download: '' }, 'Save as text'), h('button.quiet', { onclick: printIt }, 'Print'))), body); draw('');
  }
  function fit(t) { t.style.height = 'auto'; t.style.height = t.scrollHeight + 4 + 'px'; }

  // ---------- cards
  async function cards(put_, opts) {
    const [q, all] = await Promise.all([api('deck?course=' + encodeURIComponent(course)), api('cards?course=' + encodeURIComponent(course))]);
    if (opts.review && q.cards.length) return review(put_, q.cards);
    const list = h('div.stack'), front = h('input.field', { placeholder: 'Front, a question or a word', maxLength: 160, 'aria-label': 'Front' }), backBox = h('input.field', { placeholder: 'Back, the answer', maxLength: 600, 'aria-label': 'Back' });
    const draw = w => {
      const found = all.filter(c => `${c.front} ${c.back}`.toLowerCase().includes(w));
      list.replaceChildren(...found.slice(0, 150).map(c => row(c)), found.length > 150 ? h('p.small', {}, `and ${found.length - 150} more. Search to find them.`) : found.length ? '' : h('p', {}, 'No cards match that.'));
    };
    const row = c => {
      const el = h('div.item.card', {}), see = () => el.replaceChildren(h('b', {}, c.front), h('p', {}, c.back), h('div.row.between', {}, page(c.star, `${c.file}, ${c.where}`), h('div.row', {}, h('button.ask', { onclick: edit }, 'Edit'), h('button.ask', { onclick: drop }, 'Remove'))));
      const edit = () => { const f = h('input.field', { value: c.front, maxLength: 160, 'aria-label': 'Front' }), b = h('textarea.field', { value: c.back, maxLength: 600, rows: 3, 'aria-label': 'Back' }); el.replaceChildren(h('form', { onsubmit: async ev => { ev.preventDefault(); try { await act('card-edit', { key: c.key, front: f.value, back: b.value }); c.front = f.value.trim(); c.back = b.value.trim(); see(); } catch (z) { oops(z); } } }, f, b, h('div.row', {}, h('button.solid', {}, 'Save'), h('button.quiet', { type: 'button', onclick: see }, 'Cancel')))); f.focus(); };
      const drop = async () => { try { await act('card-drop', { key: c.key }); el.remove(); const i = all.indexOf(c); all.splice(i, 1); note('Card removed.', h('button.ask', { onclick: async () => { await act('card-back', { key: c.key }); all.splice(i, 0, c); draw(''); document.querySelector('.toast')?.remove(); } }, 'Put it back')); } catch (z) { oops(z); } };
      see(); return el;
    };
    const make = h('form.row.new', { onsubmit: async ev => { ev.preventDefault(); try { await act('card-new', { course, front: front.value, back: backBox.value }); note('Card saved.'); paint(); } catch (z) { oops(z); } } }, front, backBox, h('button.quiet', {}, 'Add a card'));
    const n = q.cards.length;
    put_(h('div.hero', {}, h('h2', {}, n ? `${plural(n, 'card')} for today` : 'Nothing to review today'), h('p', {}, `${plural(q.due, 'card')} slipping away, ${plural(Math.min(q.new, q.new_today), 'new card')} to meet, ${plural(q.all, 'card')} in all.`), n ? h('button.solid', { onclick: () => review(put_, q.cards) }, 'Review now') : q.new ? h('p.small', {}, 'Madad shows ten new cards a day, so reviews never pile up.') : null),
      h('div.row.between', {}, search('Search your cards', draw), h('a.quiet', { href: '/api/flashcards.txt', download: 'madad-flashcards.txt' }, 'Save for Anki')), course ? make : h('p.small', {}, 'Choose a course above to add a card of your own.'), list);
    draw('');
  }
  function review(put_, cards) {
    let i = 0, right = 0; const again = new Set(), gap = n => n < 1 ? 'again' : n < 1.5 ? '1 day' : n < 45 ? Math.round(n) + ' days' : Math.round(n / 30) + ' months';
    const next = () => {
      if (i >= cards.length) { keyed = null; return put_(h('div.hero', {}, h('h2', {}, 'Done for today'), h('p', {}, `${plural(cards.length - again.size, 'card')} reviewed, ${right} remembered.`), h('div.row', {}, h('button.solid', { onclick: () => paint() }, 'Finish')))); }
      const c = cards[i]; let shown = false;
      const face = h('button.bigcard', { onclick: () => turn() }, h('strong', {}, c.front), h('span.small', {}, 'Say it, then press space')), bar = h('div.row.wide');
      const turn = () => { if (shown) return; shown = true; face.replaceChildren(h('span.small', {}, c.front), h('em', {}, c.back), h('span.small', {}, `${c.course_name}, ${c.file}, ${c.where}`)); bar.replaceChildren(...[['Forgot', 1], ['Hard', 2], ['Good', 3], ['Easy', 4]].map(([t, g]) => h('button.quiet', { onclick: () => grade(g) }, t, h('span.small', {}, gap(c.wait[g - 1]))))); };
      let busy = false;
      const grade = async g => { if (busy) return; busy = true; try { await act('card-grade', { key: c.key, grade: g }); if (!c.again) right += g > 1; if (g === 1 && !c.again) { again.add(c.key); cards.push({ ...c, again: true }); } i++; next(); } catch (z) { busy = false; oops(z); } };
      const undo = async () => { if (!i || busy) return; busy = true; try { await act('card-undo', {}); const was = cards[--i], later = cards.findIndex((x, n) => n > i && x.again && x.key === was.key); if (later > 0) { cards.splice(later, 1); again.delete(was.key); } next(); } catch (z) { busy = false; oops(z); } };
      keyed = e => { if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); turn(); } else if (shown && '1234'.includes(e.key)) grade(+e.key); else if (e.key.toLowerCase() === 'u') undo(); };
      put_(h('div.deal', {}, h('div.row.between', {}, h('span.small', {}, c.name + (c.new ? ', new' : '')), h('span.small', {}, `${i + 1} of ${cards.length}`)), h('div.meter', { style: `--w:${100 * i / cards.length}%` }, h('i')), face, bar, h('div.row.between', {}, h('button.ask', { onclick: undo, disabled: !i }, 'Undo'), h('button.ask', { onclick: async () => { try { await act('card-drop', { key: c.key }); cards.splice(i, 1); next(); } catch (z) { oops(z); } } }, 'Never show this card'))));
      face.focus({ preventScroll: true });
    };
    next();
  }

  // ---------- files: read anything, start to end
  const KIND = { lecture: 'Lectures', book: 'Books', practice: 'Labs, quizzes and papers', skip: 'Outlines and other papers' };
  async function files(put_) {
    const all = await api('files?course=' + encodeURIComponent(course)), list = h('div.stack');
    const draw = w => {
      const f = all.filter(x => `${x.title} ${x.name} ${x.course_name}`.toLowerCase().includes(w));
      list.replaceChildren(...Object.entries(KIND).map(([k, t]) => { const mine = f.filter(x => (KIND[x.kind] ? x.kind : 'lecture') === k); return mine.length ? h('section', {}, h('h3', {}, t), h('div.list', {}, mine.slice(0, 200).map(x => h('button', { onclick: () => read(x.star), title: x.name }, h('b', {}, x.title), h('span', {}, x.read ? `${Math.min(99, Math.round(100 * x.read / x.n)) || 1}% read` : plural(x.n, 'part')), course ? null : h('span', {}, x.course_name))))) : ''; }), f.length ? '' : h('p', {}, 'No file matches that.'));
    };
    const fresh_ = h('button.quiet', { onclick: () => close(() => manageFiles(course)) }, 'Add or change files');
    put_(h('div.row.between', {}, search('Search your files', draw), fresh_), list); draw('');
  }

  // ---------- past papers
  async function papers(put_, opts, live) {
    const P = await api('papers'), mine = P.files.filter(f => !course || f.course === course);
    const mins = h('select.field', { 'aria-label': 'Time' }, [[0, 'No clock'], [15, '15 minutes'], [30, '30 minutes'], [60, '1 hour'], [90, '1 hour 30'], [120, '2 hours'], [180, '3 hours']].map(([v, t]) => h('option', { value: v }, t)));
    const text = h('textarea.field', { rows: 6, placeholder: 'Paste the questions, numbered 1. 2. 3.', 'aria-label': 'Pasted paper' });
    const start = async b => { note('Finding the questions and their pages. This takes a few seconds.'); try { sit(put_, live, await act('paper', { ...b, minutes: +mins.value })); } catch (z) { oops(z); } };
    put_(h('div.hero', {}, h('h2', {}, 'Choose a paper'), h('p', {}, 'Madad finds the questions, and for each one the page of your own notes nearest to the answer. You write, then mark yourself.')),
      h('label.small', {}, 'Time', mins),
      P.mine.length ? h('section', {}, h('h3', {}, 'Your papers'), h('div.list', {}, P.mine.map(p => h('button', { onclick: async () => { try { sit(put_, live, await api('paper/' + p.id)); } catch (z) { oops(z); } } }, h('b', {}, p.title), h('span', {}, p.finished ? `${p.got} of ${p.of}` : 'not finished'), h('span', {}, `${day(p.t)}, ${plural(p.n, 'question')}`))))) : null,
      mine.length ? h('section', {}, h('h3', {}, 'From your files'), h('div.list', {}, mine.slice(0, 80).map(f => h('button', { onclick: () => start({ star: f.star }) }, h('b', {}, f.title), h('span', {}, f.exam ? 'Exam or quiz' : 'Lab or assignment'), h('span', {}, f.course_name + (f.solved ? ', has the solutions in it' : '')))))) : h('p', {}, 'No past papers among your files yet. Paste one below.'),
      h('section', {}, h('h3', {}, 'Paste one'), text, h('button.quiet', { onclick: () => text.value.trim() && start({ text: text.value, course }) }, 'Find the questions')));
  }
  function sit(put_, live, p) {
    clearInterval(ticking); const t0 = Date.now(), clock = h('span.clock');
    const tick = () => { if (!live()) return clearInterval(ticking); const s = Math.floor((Date.now() - t0) / 1000), left = p.minutes * 60 - s; const v = p.minutes ? Math.max(0, left) : s; clock.textContent = `${Math.floor(v / 60)}:${String(v % 60).padStart(2, '0')}`; if (p.minutes && left <= 0) { clearInterval(ticking); clock.textContent = 'Time is up'; } };
    if (!p.finished) { ticking = setInterval(tick, 1000); tick(); }
    const save = (n, b) => act('paper-save', { id: p.id, n, ...b }).catch(z => oops({ message: 'Not saved: ' + z.message }));
    const q = (x, n) => {
      const a = h('textarea', { value: x.answer, placeholder: 'Your answer', 'aria-label': `Answer ${n + 1}`, oninput: () => { x.answer = a.value; fit(a); clearTimeout(a.timer); a.timer = setTimeout(() => save(n, { answer: a.value }), 800); } }); setTimeout(() => fit(a));
      const after = h('div.stack.noprint'), reveal = () => after.replaceChildren(x.hits.length ? h('div', {}, h('p.small', {}, 'The nearest pages in your notes. Madad may be wrong, so check.'), x.hits.map(i => h('div.claim', {}, i.text, page(i.star, `${i.file}, ${i.where}`)))) : h('p.small', {}, 'Madad found no page close enough to this question.'),
        h('div.row', {}, h('span.small', {}, 'How did you do?'), h('div.seg', {}, [[0, 'Missed'], [0.5, 'Partly'], [1, 'Got it']].map(([v, t]) => h('button', { 'aria-pressed': String(x.mark === v), onclick: e => { x.mark = v; e.target.parentNode.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b === e.target)); save(n, { mark: v }); } }, t)))));
      if (x.mark !== null || p.finished) reveal(); else after.append(h('button.ask', { onclick: reveal }, 'Show the page and mark myself'));
      return h('div.item.question', {}, h('div.row.between', {}, h('b', {}, `Question ${n + 1}`), x.marks > 1 ? h('span.small', {}, `${x.marks} marks`) : ''), h('p.ink.pre', {}, x.text), a, after);
    };
    const end = async () => { clearInterval(ticking); try { const r = await act('paper-finish', { id: p.id }); p.finished = true; sit(put_, live, p); main.prepend(h('div.hero', {}, h('h2', {}, r.marked ? `${r.got} of ${r.of}` : 'Now mark yourself'), h('p', {}, r.marked < p.questions.length ? `You have marked ${r.marked} of ${p.questions.length}. Press Update after the rest.` : 'That is your own marking.'), r.weak.length ? [h('h3', {}, 'Study these next'), h('div.row', {}, r.weak.slice(0, 5).map(t => h('button.quiet', { onclick: () => study(t.topic) }, t.name)))] : null, r.files.length ? h('p.small', {}, 'Most of this paper is near: ' + r.files.slice(0, 3).map(f => f.file).join(', ') + '.') : null)); main.scrollTop = 0; root.querySelector('.page-body').scrollTop = 0; } catch (z) { oops(z); } };
    put_(h('div.row.between.sticky-top.noprint', {}, h('h3', {}, p.title), h('div.row', {}, p.finished ? null : clock, h('button.quiet', { onclick: printIt }, 'Print'), h('button.quiet', { onclick: async ev => { const b = ev.currentTarget; if (!b.dataset.sure) { b.dataset.sure = '1'; b.textContent = 'Delete it and your answers?'; return; } try { await act('paper-drop', { id: p.id }); paint(); } catch (z) { oops(z); } } }, 'Delete'), h('button.solid', { onclick: end }, p.finished ? 'Update' : 'Finish'))), h('div.stack', {}, p.questions.map(q)));
  }

  // ---------- revision sheet
  let chosen = new Set();
  async function revise(put_) {
    const S = state(); if (!course) return put_(h('div', {}, h('h2', {}, 'Choose a course'), h('p', { style: 'margin-top:8px' }, 'One printable sheet for the night before: key words, main points, your highlights and the questions you got wrong.')), S.groups(c => h('button', { onclick: () => { course = c.id; paint(); } }, h('b', {}, c.name))));
    const topics = S.constellations.filter(k => k.course === course).sort((a, b) => b.size - a.size); chosen = new Set([...chosen].filter(i => S.constellations[i]?.course === course));
    const out = h('div'), box = h('div.chips.noprint', {}, topics.map(k => h('button', { 'aria-pressed': String(chosen.has(k.id)), onclick: e => { const on = chosen.delete(k.id) ? false : !!chosen.add(k.id); e.currentTarget.setAttribute('aria-pressed', String(on)); make(); } }, k.name)));
    let turn = 0;
    const make = async () => {
      const me = ++turn; out.replaceChildren(h('div.work', {}, 'Gathering it')); let r;
      try { r = await api(`revise?course=${encodeURIComponent(course)}&topics=${[...chosen].join()}`); } catch (z) { return out.replaceChildren(fail(z)); }
      if (me !== turn) return; const t = r.topics.filter(x => x.words.length || x.ideas.length || x.marks.length || x.note || x.wrong.length);
      out.replaceChildren(h('div.sheet-paper', {}, h('h2', {}, S.courses.find(c => c.id === course).name), t.length ? t.map(x => h('section', {}, h('h3', {}, x.name), x.words.length ? h('dl', {}, x.words.flatMap(w => [h('dt', {}, w.term), h('dd', {}, w.text)])) : null, x.ideas.length ? h('ul', {}, x.ideas.map(i => h('li', {}, i.text))) : null, x.marks.length ? [h('h4', {}, 'You highlighted'), h('ul', {}, x.marks.map(m => h('li', {}, h('mark', {}, m))))] : null, x.wrong.length ? [h('h4', {}, 'You got these wrong'), h('ul', {}, x.wrong.map(m => h('li', {}, m)))] : null, x.note ? [h('h4', {}, 'Your notes'), h('p.pre', {}, x.note)] : null)) : h('p', {}, 'These topics are mostly formulas or pictures, so there is nothing in words to gather. Highlight the pages while you read and they will appear here.')));
    };
    put_(h('div.row.between.noprint', {}, h('p', {}, 'Every topic, or only the ones you press.'), h('button.solid', { onclick: printIt }, 'Print or save as PDF')), box, out); make();
  }

  // ---------- progress
  async function progress(put_) {
    const o = await api('overview'), bar = (v, t) => h('div.bar', { style: `--w:${100 * v}%` }, h('span', {}, t), h('span', {}, pct(v)), h('i'));
    put_(h('div.hero', {}, h('h2', {}, o.minutes ? `${plural(o.minutes, 'minute')} studied` : o.asked ? `${pct(o.right / o.asked)} of questions right` : 'Nothing measured yet'), h('p', {}, o.asked ? `${o.right} of ${o.asked} questions right${o.streak > 1 ? `, ${o.streak} days in a row` : ''}. ${plural(o.cards.due, 'card')} due.` : 'Study one topic or answer a few questions, and this page fills in.')),
      o.weak.length ? h('section', {}, h('h3', {}, 'Weakest first'), h('div.list', {}, o.weak.map(w => h('button', { onclick: () => study(w.topic) }, h('b', {}, w.name), h('span', {}, 'Study'), h('span', {}, `${w.course_name}, ${w.why}`))))) : null,
      h('section', {}, h('h3', {}, 'Your courses'), h('div.grid', {}, o.courses.map(c => h('button.item', { onclick: () => close(async () => { await go('study'); D.way({ course: c.id, topics: [] }); }) }, h('b', {}, c.name), !c.begun && !c.asked ? h('span.small', {}, `${plural(c.topics, 'topic')}, not started`) : h('div.bars', {}, bar(c.topics ? c.begun / c.topics : 0, `${c.begun} of ${c.topics} topics begun`), c.recall !== null && bar(c.recall, 'remembered, forecast'), c.asked ? bar(c.right / c.asked, `${c.right} of ${c.asked} questions right`) : null), c.minutes ? h('span.small', {}, plural(c.minutes, 'minute')) : null)))));
  }

  // ---------- deadlines, for the Today panel
  function deadlines() {
    const box = h('details.odd'), S = state();
    const paintIt = rows => {
      const t = h('input.field', { placeholder: 'What is due', maxLength: 120, 'aria-label': 'What is due' }), dt = h('input.field', { type: 'date', 'aria-label': 'Date' }), c = h('select.field', { 'aria-label': 'Course' }, S.options('', 'Any course'));
      const set = async (a, b) => { try { const r = await act(a, b); paintIt(r); } catch (z) { oops(z); } }, when = n => n < 0 ? 'late' : n === 0 ? 'today' : n === 1 ? 'tomorrow' : `${n} days`;
      const todo = rows.filter(x => !x.done);
      box.replaceChildren(h('summary', {}, todo.length ? `Deadlines: ${todo[0].title}${todo[0].course_name ? ', ' + todo[0].course_name : ''}, ${when(todo[0].days)}` : 'Deadlines'), ...rows.map(x => h('label.due', {}, h('input', { type: 'checkbox', checked: x.done, disabled: !x.id, 'aria-label': 'Done', onchange: e => set('deadline-done', { id: x.id, done: e.target.checked }) }), h('span', { className: x.done ? 'off' : '' }, x.title, h('span.small', {}, ' ' + x.course_name)), h('span.small', {}, when(x.days)), x.id ? h('button.ask', { 'aria-label': 'Delete ' + x.title, onclick: e => { e.preventDefault(); set('deadline-drop', { id: x.id }); } }, '×') : h('span'))),
        h('form.due-new', { onsubmit: e => { e.preventDefault(); set('deadline', { title: t.value, date: dt.value, course: c.value }); } }, t, dt, c, h('button.quiet', {}, 'Add')), todo.length ? h('a.ask', { href: '/api/calendar.ics', download: 'madad-deadlines.ics' }, 'Put these in my calendar') : '');
    };
    api('deadlines').then(r => { paintIt(r); box.open = r.some(x => !x.done && x.days <= 7); }, () => box.remove()); return box;
  }

  // ---------- the command bar
  let filesKnown = null, shutBar = () => { };
  async function palette(first = '') {
    if (document.querySelector('#bar')) return shutBar(); const S = state();
    const was = document.activeElement, box = h('input', { placeholder: 'Find a topic, a file or an action', 'aria-label': 'Find anything', value: first, maxLength: 300 }), list = h('div.results', { role: 'listbox' }), dlg = h('div', { id: 'bar', onclick: e => { if (e.target === dlg) shut(); } }, h('div', { role: 'dialog', 'aria-label': 'Find anything' }, box, list));
    shutBar = () => shut(); const shut = () => { dlg.remove(); was?.focus?.({ preventScroll: true }); }, out = f => () => { shut(); if (!root.hidden) close(f); else if (document.body.classList.contains('desk')) D.leave(f); else f(); };
    const acts = [['Start studying', () => go('study')], ['Review my cards', () => open('cards', { review: true })], ['My notes and highlights', () => open('notes')], ['My files', () => open('files')], ['Sit a past paper', () => open('papers')], ['Make a revision sheet', () => open('revise')], ['My progress', () => open('progress')], ['Quiz me', () => go('quiz')], ['Ask a question', () => go('ask')], ['What will I forget', () => go('remember')], ['Add notes or change my courses', () => go('library')], ['Check for new files', () => go('library')], ['Organize a messy folder', () => go('organize')], ['Settings and shortcuts', () => go('settings')], ['Back up my work', () => go('settings')], ['The science', () => go('science')], ['The whole sky', () => go('explore')]];
    const rows = () => [...acts.map(([t, f]) => ({ t, k: '', f })), ...S.courses.map(c => ({ t: c.name, k: 'Course', f: () => { go('explore'); openCourse(c); } })), ...S.courses.map(c => ({ t: `Files of ${c.name}`, k: 'Add, move or remove', f: () => manageFiles(c.id) })), ...S.constellations.map(c => ({ t: c.name, k: S.courses.find(x => x.id === c.course)?.name, f: () => { go('explore'); openTopic(c.id); } })), ...(filesKnown || []).map(f => ({ t: f.title, k: f.course_name, f: () => D.read(f.star, () => go('explore')) }))];
    let at = 0, shown = [];
    const draw = () => {
      const w = box.value.trim().toLowerCase(), ws = w.split(/\s+/).filter(Boolean);
      const score = r => { const t = r.t.toLowerCase(); return t.startsWith(w) ? 0 : t.includes(w) ? 1 : 2; };
      shown = rows().filter(r => ws.every(x => `${r.t} ${r.k}`.toLowerCase().includes(x))).sort((a, b) => w ? score(a) - score(b) : 0).slice(0, 9);
      if (w.length > 2) shown.push({ t: box.value.trim(), k: 'Ask your notes', f: () => askThis(box.value.trim()) }, { t: box.value.trim(), k: 'Search every page', f: () => findThis(box.value.trim()) });
      at = Math.min(at, Math.max(0, shown.length - 1));
      list.replaceChildren(...shown.map((r, i) => h('button', { role: 'option', 'aria-selected': String(i === at), onclick: out(r.f), onpointermove: () => { if (at !== i) { at = i; [...list.children].forEach((x, n) => x.setAttribute('aria-selected', String(n === at))); } } }, h('b', {}, r.t), h('span.small', {}, r.k)))); list.children[at]?.scrollIntoView({ block: 'nearest' });
    };
    box.addEventListener('input', () => { at = 0; draw(); });
    dlg.addEventListener('keydown', e => { e.stopPropagation(); if (e.key === 'Escape') shut(); else if (e.key === 'Enter' && shown[at]) { e.preventDefault(); out(shown[at].f)(); } else if (/Arrow(Up|Down)/.test(e.key)) { e.preventDefault(); at = (at + (e.key === 'ArrowDown' ? 1 : -1) + shown.length) % shown.length; draw(); } });
    document.body.append(dlg); box.focus(); draw();
    if (!filesKnown) try { filesKnown = await api('files'); draw(); } catch { /* files are simply not offered */ }
  }

  // ---------- settings
  const look = () => { document.documentElement.style.setProperty('--zoom', keep('zoom', 1)); G.light(keep('light', false)); };
  function settings() {
    const seg = (label, k, opts, d, after) => h('div', {}, h('h3', {}, label), h('div.seg', { role: 'group', 'aria-label': label }, opts.map(([v, t]) => h('button', { 'aria-pressed': String(keep(k, d) === v), onclick: e => { put(k, v); e.target.parentNode.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b === e.target)); look(); after?.(); } }, t))));
    const file = h('input', { type: 'file', accept: '.zip', hidden: true, onchange: () => { const f = file.files[0]; if (f) ask.replaceChildren(h('p.ink', {}, `Replace your notes, cards and scores with the ones in ${f.name}? What you have now is kept in a separate folder.`), h('div.row', {}, h('button.solid', { onclick: async () => { try { const r = await fetch('/api/restore', { method: 'POST', headers: { 'X-Madad': '1' }, body: f }), j = await r.json(); if (!r.ok) throw new Error(j.error); location.assign('/?born'); } catch (z) { ask.replaceChildren(fail(z)); } } }, 'Replace'), h('button.quiet', { onclick: () => ask.replaceChildren() }, 'Cancel'))); file.value = ''; } }), ask = h('div');
    const keys = [['Ctrl K', 'Find anything'], ['1 to 6', 'Sky, Study, Ask, Quiz, Remember, Notebook'], ['/', 'Ask'], ['Space, then 1 to 4', 'Turn and grade a card'], ['U', 'Undo a grade'], ['1 to 4', 'Answer a question'], ['F', 'Focus, at the desk'], ['Left, right', 'Turn the page'], ['T', 'Play the demo'], ['Esc', 'One step back']];
    document.body.classList.add('side'); G.home();
    show(h('h2', {}, 'Settings'), seg('Size of text', 'zoom', [[.9, 'Small'], [1, 'Normal'], [1.15, 'Large'], [1.3, 'Largest']], 1), seg('The sky', 'light', [[false, 'Full'], [true, 'Light, for a slow laptop']], false), seg('Movement', 'calm', [[false, 'On'], [true, 'Off']], false, () => note('It changes when you open Madad again.')),
      h('div', {}, h('h3', {}, 'Your work'), h('p', {}, 'Your notes, cards, scores and plans, in one file. Your lecture files are not in it.'), h('div.row', {}, h('a.quiet', { href: '/api/backup.zip', download: 'madad-backup.zip' }, 'Back up'), h('button.quiet', { onclick: () => file.click() }, 'Restore'), file), ask),
      h('div', {}, h('h3', {}, 'Shortcuts'), h('dl.keys', {}, keys.flatMap(([k, t]) => [h('dt', {}, k), h('dd', {}, t)]))), h('button.quiet', { onclick: () => go('science') }, 'How Madad works'));
  }
  addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); if (!document.body.classList.contains('closed')) palette(); return; }
    if (root.hidden || document.querySelector('#bar')) return;
    if (e.key === 'Escape') { e.preventDefault(); return close(); }
    if (/INPUT|SELECT|TEXTAREA/.test(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return; keyed?.(e);
  });
  addEventListener('beforeunload', saveAll);
  look();
  return { open, close, shut: () => shutBar(), palette, settings, deadlines, note, paper: quizOn };
}
