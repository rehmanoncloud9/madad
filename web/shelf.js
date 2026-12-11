// The student's courses: adding notes, what changed on disk, and putting files
// where they belong. Shows what brain/shelf.py decides; keeps no logic of its own.
export function makeShelf({ h, api, state, G, desk, show, stage, middle, fail, go, here, note, backTo, plural, num, openTopic, openCourse }) {
  const KIND = { lecture: 'Lectures', book: 'Books', practice: 'Labs, quizzes and papers', skip: 'Outlines and other papers' };
  const enc = encodeURIComponent, $ = s => document.querySelector(s);
  let folders = [], aim = '';      // aim: the course a dropped file should join

  // A button that asks once before it does something that is hard to take back.
  function sure(text, question, act, cls = 'button.ask') {
    const b = h(cls, { onclick: async () => {
      if (!b.dataset.sure) { b.dataset.sure = '1'; b.textContent = question; b.classList.add('warned'); setTimeout(() => { if (!b.disabled) { delete b.dataset.sure; b.textContent = text; b.classList.remove('warned'); } }, 5000); return; }
      b.disabled = true; try { await act(); } catch (e) { b.disabled = false; delete b.dataset.sure; b.textContent = text; b.classList.remove('warned'); note(e.message); }
    } }, text); return b;
  }
  const change = async (action, body) => { await api('shelf/' + action, body); pulse(); watch(); };
  const now = async (action, body) => { await api('shelf/' + action, body); location.assign('/?born=courses'); };

  const semList = () => h('datalist', { id: 'terms' }, [1, 2, 3, 4, 5, 6, 7, 8].map(n => h('option', { value: 'Semester ' + n })));
  // ---------- every course
  async function courses() {
    aim = ''; document.body.classList.toggle('side', !!state().stars); G.home(); let j, L;
    try { [j, L] = await Promise.all([api('shelf'), api('library')]); } catch (e) { return show(fail(e)); }
    if (here() !== 'library') return;
    if (L.job.status === 'running') return watch();
    if (L.result && L.job.kind === 'scan') return confirm(L.result);
    if (!j.courses.length) return add();
    document.body.classList.add('side');
    const live = j.courses.filter(c => !c.hidden), terms = [...new Set(j.courses.map(c => c.term))].sort((a, b) => (b === j.now) - (a === j.now)), known = terms.filter(Boolean), out = h('div.stack');
    const check = h('button.quiet', { onclick: async () => { check.disabled = true; check.textContent = 'Looking in your folders'; try { paintCheck(out, await api('library/check')); } catch (e) { note(e.message); } check.disabled = false; check.textContent = 'Check for changes'; } }, 'Check for changes');
    const row = c => h('button', { onclick: () => manage(c.id) }, h('b', {}, c.name), h('span', {}, c.hidden ? 'put away' : plural(c.files, 'file')), c.missing ? h('span.gap', {}, `${plural(c.missing, 'file')} moved or deleted`) : null);
    const part = t => {
      const mine = j.courses.filter(c => c.term === t), on = mine.filter(c => !c.hidden), off = mine.filter(c => c.hidden), ids = x => x.map(c => c.id), list = h('div.list', {}, mine.map(row));
      if (!known.length && mine.length < 2) return list;
      const sem = h('input.field', { placeholder: 'Semester 3', maxLength: 30, list: 'terms', 'aria-label': 'Which semester' });
      const acts = t ? h('div.row.acts', {}, on.length && terms.length > 1 && h('button.ask', { onclick: async () => { await go('explore'); state().show?.(t); G.home(1500); } }, 'See it in the sky'), t !== j.now && on.length && known.length > 1 ? h('button.ask', { onclick: () => now('now', { term: t }).catch(e => note(e.message)) }, 'This is my semester now') : null,
        on.length && on.length < live.length ? sure('Put away', `Hide ${plural(on.length, 'course')}?`, () => now('hide', { ids: ids(on) })) : null, off.length ? h('button.ask', { onclick: () => now('show', { ids: ids(off) }).catch(e => note(e.message)) }, off.length === mine.length ? 'Bring back' : 'Bring back the rest') : null)
        : h('form.row.nowrap', { onsubmit: async e => { e.preventDefault(); if (sem.value.trim()) try { await now('term', { ids: ids(mine), term: sem.value }); } catch (x) { note(x.message); } } }, sem, h('button.quiet', { style: 'flex:none' }, 'Set for all'));
      const d = h('details.odd.sem', {}, h('summary', {}, h('b', {}, t || 'No semester yet'), h('span.small', {}, t === j.now && known.length > 1 ? 'now' : off.length === mine.length ? 'put away' : plural(mine.length, 'course'))), list, acts);
      d.open = terms.length < 3 || t === j.now; return d;
    };
    show(h('h2', {}, 'My courses'), h('p', {}, `${plural(live.length, 'course')}${known.length > 1 ? ` in ${plural(known.length, 'semester')}` : ''}, ${plural(live.reduce((n, c) => n + c.files, 0), 'file')}. Open one to change it.`),
      h('div.row', {}, h('button.solid', { onclick: add }, 'Add notes'), check), out, semList(), h('div', {}, terms.map(part)),
      known.length > 1 && !j.by_term ? h('div.row.between', {}, h('span.small', {}, 'Your sky can keep each semester together.'), h('button.ask', { onclick: () => now('arrange', {}).catch(e => note(e.message)) }, 'Group it')) : null,
      j.left_out ? h('div.row.between', {}, h('span.small', {}, `${plural(j.left_out, 'file')} you removed will not be added again.`), h('button.ask', { onclick: async e => { const b = e.currentTarget; try { await api('shelf/forgive', {}); b.parentNode.remove(); } catch (x) { note(x.message); } } }, 'Allow')) : null,
      h('button.ask', { onclick: () => go('organize') }, 'Tidy a messy folder'));
  }
  function paintCheck(out, r) {
    const list = (rows, t) => h('details.odd', {}, h('summary', {}, t), rows.slice(0, 60).map(x => h('div.small.clip', { title: x.path }, x.name + (x.course_name ? `, ${x.course_name}` : '')))), one = [];
    if (r.new.length) one.push(list(r.new, plural(r.new.length, 'new file')), h('button.solid', { onclick: () => scan(r.new.map(f => f.path)) }, 'Add them'));
    if (r.changed.length) one.push(list(r.changed, `${plural(r.changed.length, 'file')} edited since`), h('button.quiet', { onclick: async () => { try { await api('library/refresh', {}); pulse(); watch(); } catch (e) { note(e.message); } } }, 'Read the new versions'));
    if (r.missing.length) one.push(list(r.missing, `${plural(r.missing.length, 'file')} no longer where they were`), h('div.row', {}, h('button.quiet', { onclick: find }, 'Find their folder'), h('span.small', {}, 'Or open the course to remove them.')));
    if (r.moved.length) one.push(h('p.small', {}, `${plural(r.moved.length, 'file')} moved or renamed. Madad found ${r.moved.length === 1 ? 'it' : 'them'}.`));
    if (r.away?.length) one.push(h('p.small', {}, `${r.away.join(' and ')} is not connected. Plug it in to check the notes on it. You can still study them.`));
    out.replaceChildren(...(one.length ? one : [h('p.ink', {}, 'Everything is up to date.')]));
  }
  async function find() {
    try { const p = (await api('library/pick', {})).path; if (!p) return; await api('library/find', { folder: p }); pulse(); watch(); } catch (e) { note(e.message); }
  }

  // ---------- one course
  async function manage(cid) {
    let c, all; try { [c, all] = await Promise.all([api('shelf/' + enc(cid)), api('shelf')]); } catch (e) { return show(fail(e), h('button.solid', { onclick: courses }, 'Back')); }
    if (here() !== 'library') return; aim = cid; document.body.classList.add('side'); if (c.shown) G.focusCourse(cid);
    const on = new Set(), others = all.courses.filter(x => x.id !== cid), foot = h('div.sticky', { hidden: true });
    const name = h('textarea.field.title', { rows: 1, value: c.name, maxLength: 60, 'aria-label': 'Course name', onkeydown: e => { if (e.key === 'Enter') { e.preventDefault(); name.blur(); } }, onchange: async () => { const n = name.value.trim(); if (!n) { name.value = c.name; return; } try { await api('shelf/rename', { id: cid, name: n }); c.name = n; const s = state().courses.find(x => x.id === cid); if (s) { s.name = n; G.renameLabel(cid, n); } note('Renamed.'); } catch (e) { note(e.message); } } });
    const paint = () => {
      foot.hidden = !on.size; if (!on.size) return; const rels = [...on];
      const to = h('select.field', { 'aria-label': 'Move to', onchange: async () => { const v = to.value; if (!v) return; if (v === '*') { const n = h('input.field', { placeholder: 'Name of the new course', maxLength: 60, 'aria-label': 'Name of the new course' }); foot.replaceChildren(h('form.row.nowrap', { onsubmit: e => { e.preventDefault(); if (n.value.trim()) change('move', { id: cid, rels, name: n.value.trim() }).catch(x => note(x.message)); } }, n, h('button.solid', {}, 'Make it'))); return n.focus(); } change('move', { id: cid, rels, to: v }).catch(x => note(x.message)); } },
        h('option', { value: '' }, 'Move to'), others.map(x => h('option', { value: x.id }, x.name + (x.hidden ? ', hidden' : ''))), h('option', { value: '*' }, 'A new course'));
      foot.replaceChildren(h('div.row.nowrap', {}, h('span', { style: 'flex:none' }, `${on.size} chosen`), to, sure('Remove', 'Remove them?', () => change('remove', { id: cid, rels }), 'button.quiet')), h('p.small', {}, 'Only Madad forgets them. The files stay on your computer.'));
    };
    // Fifteen files called Intro are told apart by their folder.
    const count = {}; c.rows.forEach(f => { count[f.title] = (count[f.title] || 0) + 1; });
    const same = f => count[f.title] > 1 && f.rel.split('/').slice(-2, -1)[0] || '';
    const row = f => h('div.file', {}, c.editable ? h('input', { type: 'checkbox', 'aria-label': 'Choose ' + f.title, onchange: e => { e.target.checked ? on.add(f.rel) : on.delete(f.rel); paint(); } }) : null,
      f.star >= 0 ? h('button', { title: f.path || f.name, onclick: () => { desk().read(f.star, () => { go('library').then(() => manage(cid)); }); } }, f.title, same(f) && h('span.small.from', {}, ` ${same(f)}`)) : h('span', { title: f.path }, f.title),
      h('span.small' + (f.missing ? '.gap' : ''), {}, f.missing ? 'file moved' : f.star < 0 && c.shown ? 'could not be read' : f.read ? `${Math.min(99, Math.round(100 * f.read / f.n)) || 1}% read` : ''));
    const term = h('input.field', { value: c.term, maxLength: 30, placeholder: 'Semester 3', 'aria-label': 'Semester', list: 'terms', onchange: async () => { try { await api('shelf/term', { id: cid, term: term.value }); note('Saved.'); } catch (e) { note(e.message); } } });
    const join = h('select.field', { 'aria-label': 'Join with', onchange: () => { const o = others.find(x => x.id === join.value); joining.replaceChildren(o ? sure(`Join with ${o.name}`, `Put all ${c.files} files in ${o.name}?`, () => change('join', { id: cid, to: o.id }), 'button.quiet') : ''); } }, h('option', { value: '' }, 'Join with another course'), others.map(x => h('option', { value: x.id }, x.name))), joining = h('div');
    show(backTo('My courses', courses), name, h('p', {}, `${plural(c.files, 'file')}${c.shown ? ` in ${plural(c.topics, 'topic')}` : ', hidden from your sky'}.`),
      c.editable ? h('div.row', {}, h('button.solid', { onclick: () => pick(cid, true) }, 'Add files'), h('button.quiet', { onclick: () => pick(cid, false) }, 'Add a folder')) : h('p.small', {}, 'This course was added in an older version of Madad, so its files cannot be changed one by one.'),
      c.editable && h('p.small', {}, 'You can also drag files anywhere onto Madad.'), c.missing ? h('div.row.between', {}, h('span.gap', {}, `${plural(c.missing, 'file')} moved or deleted.`), h('button.quiet', { onclick: find }, 'Find their folder')) : null,
      Object.entries(KIND).map(([k, t]) => { const mine = c.rows.filter(f => f.kind === k); return mine.length ? h('section', {}, h('h3', {}, t), mine.map(row)) : null; }),
      h('details.odd', {}, h('summary', {}, 'Change this course'), h('div.stack', {}, semList(), h('label.small', {}, 'Semester', term), c.editable && others.length ? [join, joining] : null,
        h('div.row', {}, c.hidden ? h('button.quiet', { onclick: () => now('show', { ids: [cid] }).catch(e => note(e.message)) }, 'Show again') : h('button.quiet', { onclick: () => now('hide', { ids: [cid] }).catch(e => note(e.message)) }, 'Hide'), sure('Remove this course', 'Remove it from Madad?', () => change('delete', { id: cid }), 'button.quiet')),
        h('p.small', {}, 'Hiding keeps everything for later. Removing forgets the course, but never deletes your files or your own notes.'))), foot);
  }

  // ---------- adding
  async function pick(into, files) {
    try { const r = await api('library/pick', { files }); if (r.paths.length) await send(into, { paths: r.paths }); } catch (e) { note(e.message); }
  }
  async function send(into, body) {
    if (into) await api('library/add', { ...body, into }); else await api('library/scan', body.batch ? body : { folders: body.paths });
    pulse(); if (here() !== 'library') await go('library'); else watch();
  }
  const scan = paths => send('', { paths }).catch(e => note(e.message));
  async function add() {
    aim = ''; const S = state(); document.body.classList.toggle('side', !!S.stars); G.home(); let L;
    try { L = await api('library'); } catch (e) { return show(fail(e)); }
    if (here() !== 'library') return;
    const list = h('div.list'), begin = h('button.solid', { onclick: () => scan(folders) }, S.stars ? 'Read them' : 'Find my courses');
    const choose = files => async ev => { const b = ev.currentTarget; b.disabled = true; try { (await api('library/pick', { files })).paths.forEach(put); } catch (e) { note(e.message); } b.disabled = false; };
    const one = h('button.solid', { onclick: choose(false) }, 'Choose a folder'), many = h('button.quiet', { onclick: choose(true) }, 'Choose files');
    const put = p => { if (p && !folders.includes(p)) folders.push(p); draw(); };
    const draw = () => { one.className = (folders.length ? 'quiet' : 'solid') + (S.stars ? '' : ' big'); many.className = 'quiet' + (S.stars ? '' : ' big'); begin.hidden = list.hidden = !folders.length; list.replaceChildren(...folders.map(f => h('div', {}, h('b', { title: f }, f), h('button.ask', { 'aria-label': 'Remove ' + f, onclick: () => { folders = folders.filter(x => x !== f); draw(); } }, 'Remove')))); };
    (S.stars ? show : middle)(S.stars ? backTo('My courses', courses) : null, h('h2', {}, S.stars ? 'Add notes' : 'Where are your notes?'),
      h('p', {}, 'Choose any folder, however messy, or drag files in. Madad opens zips, skips duplicates and works out which course each file belongs to.'),
      h('div.row', {}, one, many), h('div.row.acts', {}, h('span.small', {}, 'Or take'), L.places.map(p => h('button.ask', { title: p.path, onclick: () => put(p.path) }, p.name))),
      list, begin, h('p.small', {}, 'Your files are only read. They are never moved, changed or uploaded.'));
    draw();
  }

  // ---------- watching the work
  const NOW = { walking: 'Looking through your folders', looking: 'Looking through your files', parsing: 'Reading', grouping: 'Working out your courses', embedding: 'Understanding', indexing: 'Indexing', filtering: 'Removing duplicates', galaxy: 'Placing your stars' };
  const STAGES = { scan: 'Reading your files', build: 'Building your sky', add: 'Adding your files', change: 'Rearranging your notes', find: 'Looking for your files' };
  // How long is left, once there is something to go by.
  const pace = { stage: '', t: 0, from: 0 };
  function left(j) {
    if (pace.stage !== j.stage || pace.total !== j.total) Object.assign(pace, { stage: j.stage, total: j.total, t: Date.now(), from: j.done });
    const n = j.done - pace.from, secs = (Date.now() - pace.t) / 1000; if (j.stage !== 'parsing' || n < 5 || secs < 8) return '';
    const s = secs / n * (j.total - j.done); return s < 50 ? ', less than a minute left' : `, about ${plural(Math.round(s / 60), 'minute')} left`;
  }
  let watching = 0;
  async function watch() {
    const me = ++watching, early = h('button.solid', { hidden: true, onclick: () => location.assign('/?born') }, 'Start with what is ready'), had = state().stars;
    const title = h('h2', {}, 'Getting ready'), count = h('p.ink'), bar = h('div.meter', {}, h('i')), file = h('p.small.clip');
    stage(title, bar, count, file, h('p.small', {}, had ? 'You can go on studying. Madad tells you when it is done.' : 'You can leave this open and keep working. If you stop, the finished files are kept.'), h('div.row', {}, early, had ? h('button.quiet', { onclick: () => go('explore') }, 'Go on studying') : null, h('button.quiet', { onclick: ev => { ev.target.disabled = true; api('library/cancel', {}).catch(() => { }); } }, 'Stop')));
    for (;;) {
      let L; try { L = await api('library'); } catch (e) { return show(fail(e)); }
      if (here() !== 'library' || me !== watching) return; const j = L.job;
      early.hidden = !(j.kind === 'build' && !had && L.stars > had);
      title.textContent = STAGES[j.kind] || 'Working'; count.textContent = (NOW[j.stage] ? NOW[j.stage] + (j.total > 1 ? ', ' : '') : '') + (j.total > 1 ? `${num(j.done)} of ${num(j.total)}${left(j)}` : NOW[j.stage] ? '' : 'Looking around'); file.textContent = j.detail || '';
      bar.style.setProperty('--w', (j.total ? 100 * j.done / j.total : 4) + '%');
      if (j.status === 'done') return finished(L);
      if (j.status === 'idle') return courses();
      if (j.status !== 'running') { api('library/reset', {}).catch(() => { }); return show(h('h2', {}, j.status === 'failed' ? 'That did not work' : 'Stopped'), h('p', {}, j.status === 'failed' ? j.detail : 'Nothing you had was lost.'), h('button.solid', { onclick: courses }, 'Back')); }
      await new Promise(r => setTimeout(r, 600));
    }
  }
  function finished(L) {
    const r = L.result; if (!r) return courses();
    if (L.job.kind === 'scan') return confirm(r);
    if (L.job.kind === 'find') { api('library/reset', {}).catch(() => { }); note(r.found ? `Found ${plural(r.found, 'file')}.` : 'Those files are not in that folder.'); return courses(); }
    if (r.news.length || r.dropped.length) return location.assign('/?born');
    report(r);
  }
  // A quiet line in the corner while Madad works and you do something else.
  let beating = false;
  async function pulse() {
    if (beating) return; beating = true; const pill = $('#job');
    for (;;) {
      let L; try { L = await api('library'); } catch { break; } const j = L.job;
      if (j.status !== 'running') { if (here() !== 'library' && ['done', 'failed'].includes(j.status)) { const ok = j.status === 'done', b = h('button.ask', { onclick: () => { document.querySelector('.toast')?.remove(); leave(() => ok && ['build', 'add', 'change'].includes(j.kind) ? location.assign('/?born') : go('library')); } }, 'Show'); note(ok ? 'Your notes are ready.' : 'Adding your notes did not work.', b, true); } break; }
      pill.hidden = here() === 'library'; pill.textContent = (STAGES[j.kind] || 'Working') + (j.total > 1 ? `, ${Math.round(100 * j.done / j.total)}%` : '');
      await new Promise(r => setTimeout(r, 1500));
    }
    pill.hidden = true; beating = false;
  }
  let leave = f => f();

  // ---------- confirming what a folder holds
  function confirm(r) {
    const S = state(), E = r.existing || [], aside = r.aside || [], apart = {}, sem = {}, sure_ = new Set(), names = {}, into = {}, strays = {};
    const fresh = c => c.counts.new + c.counts.changed, useful = r.courses.filter(fresh), known = r.courses.filter(c => !fresh(c));
    if (!useful.length && !r.unsorted.length && !aside.length) {
      if (!r.courses.length && !(r.settled || []).length) return show(h('h2', {}, 'Nothing to add'), h('p', {}, 'Madad found no readable notes there. It reads PDF, PowerPoint, Word, Excel, images and text.'), odd(r), h('button.solid', { onclick: restart }, 'Choose again'));
      return build([...r.courses.map(c => ({ key: c.key, name: c.name, into: c.into }))], []).catch(() => report({ news: [], failed: [], files_failed: [], back: [], left: r }));   // all known: only note where they are now
    }
    if (!S.stars) { G.hideLabels = true; G.scatter(r.courses.flatMap(c => c.files.slice(0, 7).map(f => ({ name: f.rel.split(/[\\/]/).pop() })))); } else { document.body.classList.add('side'); G.home(); }
    useful.forEach(c => { sure_.add(c.key); names[c.key] = c.name; into[c.key] = c.into || ''; sem[c.key] = c.term || ''; });
    r.unsorted.forEach((f, i) => { strays[i] = f.home || ''; });
    const other = h('input.field', { placeholder: 'Name of the new course', maxLength: 60, value: 'Other notes', hidden: true, 'aria-label': 'Name of the new course' });
    const go_ = h('button.solid', { onclick: async () => { go_.disabled = true; try { await build([...[...sure_].map(k => ({ key: k, name: names[k], into: into[k], term: sem[k] })), ...known.map(c => ({ key: c.key, name: c.name, into: c.into }))], [...Object.entries(strays), ...Object.entries(apart).map(([i, v]) => ['a' + i, v])].filter(([, v]) => v).map(([i, v]) => ({ i: +i.replace('a', ''), aside: i[0] === 'a', into: v === '*' ? 'new:' + (other.value.trim() || 'Other notes') : v.startsWith('g:') ? into[v.slice(2)] || 'new:' + names[v.slice(2)] : v }))); } catch (e) { note(e.message); go_.disabled = false; } } });
    const label = () => { const n = useful.filter(c => sure_.has(c.key)).reduce((a, c) => a + fresh(c), 0) + Object.values(strays).concat(Object.values(apart)).filter(Boolean).length; go_.textContent = S.stars ? `Add ${plural(n, 'file')}` : `Build my sky with ${plural(sure_.size, 'course')}`; go_.disabled = !n; other.hidden = ![...Object.values(strays), ...Object.values(apart)].includes('*'); };
    const said = c => [c.counts.new && `${c.counts.new} new`, c.counts.changed && `${c.counts.changed} edited`, c.counts.known && `${c.counts.known} already here`, c.counts.left && `${c.counts.left} you removed before`].filter(Boolean).join(', ');
    const group = c => {
      const title = h('input.field', { value: c.name, maxLength: 60, 'aria-label': 'Course name', hidden: !!into[c.key], oninput: e => { names[c.key] = e.target.value; } });
      const where = E.length ? h('select.field', { 'aria-label': 'Course for ' + c.name, onchange: e => { into[c.key] = e.target.value; title.hidden = !!e.target.value; if (!e.target.value) title.focus(); } }, h('option', { value: '' }, 'A new course'), E.map(x => h('option', { value: x.id, selected: x.id === c.into }, x.name + (x.hidden ? ', hidden' : '')))) : null;
      return h('div', { title: c.why || '' }, h('input', { type: 'checkbox', checked: true, 'aria-label': 'Include ' + c.name, onchange: e => { e.target.checked ? sure_.add(c.key) : sure_.delete(c.key); label(); } }), h('div.where', {}, where, title), h('span.small', {}, E.length ? said(c) : plural(c.files.length, 'file')));
    };
    const pickFor = (f, i) => h('select.field', { 'aria-label': 'Course for ' + f.rel, onchange: e => { strays[i] = e.target.value; label(); } }, h('option', { value: '' }, 'Leave out'), E.map(x => h('option', { value: x.id, selected: x.id === f.home }, x.name)), useful.filter(c => !c.into).map(c => h('option', { value: 'g:' + c.key }, c.name)), h('option', { value: '*' }, 'A new course'));
    // Courses under the semester they were found in, which can be put right here.
    const byTerm = () => { const ord = t => t === '*' ? -1 : t ? state().order(t) : 1e9, ts = [...new Set(useful.map(c => c.into ? '*' : c.term || ''))].sort((x, y) => ord(x) - ord(y)); return ts.map(t => { const mine = useful.filter(c => (c.into ? '*' : c.term || '') === t), list = h('div.courses', {}, mine.map(group)); if (t === '*') return ts.length > 1 ? h('section', {}, h('h3', {}, 'Courses you have'), list) : list;
      const all = h('input', { type: 'checkbox', checked: true, hidden: ts.length < 2, 'aria-label': 'Include all of ' + (t || 'these'), onchange: e => list.querySelectorAll('input[type=checkbox]').forEach(x => { if (x.checked !== e.target.checked) x.click(); }) });
      return h('section', {}, h('div.sem-head', {}, all, h('input.field', { value: t, placeholder: 'Which semester?', maxLength: 30, list: 'terms', 'aria-label': 'Semester', oninput: e => mine.forEach(c => { sem[c.key] = e.target.value; }) })), list); }); };
    // What does not look like notes, folder by folder, in case Madad is wrong.
    const dirs = {}; aside.forEach((f, i) => { const d = f.rel.split(/[\\/]/).slice(0, -1).join(' / ') || 'Loose files'; (dirs[d] ||= []).push(i); });
    const others = aside.length ? h('details.odd', {}, h('summary', {}, `${plural(aside.length, 'file')} left out, not study notes`), h('div.strays', {}, Object.entries(dirs).slice(0, 60).map(([d, ix]) => h('div', {}, h('span.clip', { title: ix.map(i => aside[i].rel.split(/[\\/]/).pop()).join('\n') }, ix.length > 1 ? `${d.split(' / ').pop()}, ${plural(ix.length, 'file')}` : aside[ix[0]].rel.split(/[\\/]/).pop()),
      h('select.field', { 'aria-label': 'What to do with ' + d, onchange: e => { ix.forEach(i => { apart[i] = e.target.value; }); label(); } }, h('option', { value: '' }, 'Leave out'), E.map(x => h('option', { value: x.id }, x.name)), useful.filter(c => !c.into).map(c => h('option', { value: 'g:' + c.key }, c.name)), h('option', { value: '*' }, 'A new course')))))) : null;
    const each = h('div.strays', {}, r.unsorted.slice(0, 80).map((f, i) => h('div', {}, h('span.clip', { title: f.path }, f.rel.split(/[\\/]/).pop()), pickFor(f, i))));
    const all = r.unsorted.length > 2 && h('select.field', { 'aria-label': 'All of them', onchange: e => { const v = e.target.value; r.unsorted.forEach((_, i) => { strays[i] = v; }); each.querySelectorAll('select').forEach(s => { s.value = v; }); label(); } }, h('option', { value: '' }, 'All of them: leave out'), E.map(x => h('option', { value: x.id }, 'All of them: ' + x.name)), h('option', { value: '*' }, 'All of them: a new course'));
    show(h('h2', {}, useful.length ? S.stars ? `${plural(useful.reduce((a, c) => a + fresh(c), 0), 'file')} to add` : `${plural(useful.length, 'course')} in ${plural(useful.reduce((a, c) => a + c.files.length, 0), 'file')}` : r.unsorted.length ? plural(r.unsorted.length, 'file') + ' to place' : 'Nothing to study here'),
      h('p', {}, useful.length ? (E.length ? 'Check that each is going to the right course.' : 'Rename any of them. Give two the same name to join them.') : r.unsorted.length ? 'Tell Madad which course they belong to.' : 'Nothing here looks like study notes. If Madad is wrong, choose a course for it below.'),
      semList(), byTerm(), r.unsorted.length ? h('section.stack', {}, useful.length ? h('h3', {}, `Which course ${r.unsorted.length === 1 ? 'is this' : 'are these'} from?`) : null, all, each) : null, others, other,
      known.length ? h('p.small', {}, `Already in Madad: ${known.map(c => c.name).join(', ')}.`) : null, odd({ ...r, unsorted: [], aside: [] }), h('div.sticky', {}, h('div.row', {}, go_, h('button.quiet', { onclick: restart }, 'Cancel'))));
    label();
  }
  async function build(courses, unsorted) { await api('library/build', { courses, unsorted }); G.clearCards(); G.hideLabels = false; pulse(); watch(); }
  async function restart() { folders = []; G.clearCards(); G.hideLabels = false; try { await api('library/reset', {}); } catch { /* already idle */ } state().stars ? courses() : add(); }
  function odd(r) {
    const rows = [['unsorted', 'not clearly any course'], ['aside', 'left out, not study notes'], ['duplicates', 'duplicates, kept once'], ['personal', 'look personal, left out'], ['unsupported', 'cannot be read by Madad'], ['failed', 'could not be opened']].filter(([k]) => r[k]?.length);
    return rows.length ? h('div', {}, rows.map(([k, t]) => h('details.odd', {}, h('summary', {}, `${num(r[k].length)} ${t}`), r[k].slice(0, 40).map(x => h('div.small.clip', { title: x.reason || '' }, (x.name || x.rel || String(x)) + (x.reason ? '. ' + x.reason : '')))))) : null;
  }

  // ---------- what changed, and the new stars lit up in the sky
  function report(r) {
    api('library/reset', {}).catch(() => { }); folders = [];
    const n = r.news, sum = k => n.reduce((a, c) => a + c[k].length, 0), names = t => t.length > 3 ? `${t.slice(0, 3).join(', ')} and ${t.length - 3} more` : t.join(', ');
    const fresh = n.filter(c => c.new), a = sum('added'), ch = sum('changed'), rm = sum('removed'), shown = n.filter(c => state().courses.some(x => x.id === c.id));
    const title = fresh.length ? (fresh.length === state().courses.length ? 'Your sky is ready' : fresh.length === 1 ? `${fresh[0].name} is in your sky` : `${fresh.length} new courses`) : a && n.length === 1 ? `${plural(a, 'new file')} in ${n[0].name}` : a ? plural(a, 'new file') : ch ? `${plural(ch, 'file')} brought up to date` : r.dropped?.length ? `${r.dropped[0].name} is gone from Madad` : rm ? `${plural(rm, 'file')} removed` : r.failed?.length ? 'That did not work' : 'Nothing new';
    const stars = shown.flatMap(c => [...c.added, ...c.changed].flatMap(f => f.stars)), lit = !fresh.length && stars.length;
    const file = (f, c) => h('button', { onclick: () => desk().read(f.stars[0], () => go('explore')) }, h('b', {}, f.name), h('span', {}, n.length > 1 ? c.name : plural(f.n, 'page')));
    const files = shown.filter(c => !c.new).flatMap(c => [...c.added, ...c.changed].map(f => file(f, c))), first = shown.find(c => c.added.length || c.changed.length), topics = shown.flatMap(c => c.topics);
    show(h('h2', {}, title),
      h('p', {}, fresh.length ? `${names(fresh.map(c => `${c.name} with ${plural(c.files, 'file')}`))}.` : lit ? (stars.length === 1 ? 'It is' : 'They are') + ' lit up in your sky. Your highlights, cards and scores are where you left them.' : n.length || r.dropped?.length ? 'Your files are untouched, and your own notes are kept.' : r.elsewhere?.length ? `Already in ${names([...new Set(r.elsewhere.map(x => x.course))])}. Open that course to move ${r.elsewhere.length === 1 ? 'it' : 'them'}.` : r.failed?.length ? '' : 'Everything there is already in Madad.'),
      r.back?.length ? h('p.ink', {}, `${names(r.back)} was hidden, so it is shown again.`) : null,
      h('div.row', {}, lit ? h('button.solid', { onclick: () => desk().read(stars[0], () => go('explore')) }, 'Read the first page') : fresh.length ? h('button.solid', { onclick: () => go('study') }, 'Start studying') : null, h('button.quiet', { onclick: () => first && !fresh.length ? openCourse(state().courses.find(c => c.id === first.id)) : go('explore') }, first && !fresh.length ? 'See the course' : 'See the sky')),
      files.length ? h('div.list', {}, files.slice(0, 30)) : null, topics.length ? h('section', {}, h('h3', {}, 'New topics'), h('div.list', {}, topics.map(t => h('button', { onclick: () => openTopic(t.id) }, h('b', {}, t.name))))) : null,
      (r.failed || []).map(f => h('p.gap', {}, `${f.name}: ${f.reason.replace(/^\w+(?:Error|Failure): /, '')}.`)), r.files_failed?.length ? h('details.odd', {}, h('summary', {}, `${plural(r.files_failed.length, 'file')} could not be read`), r.files_failed.map(f => h('div.small', {}, `${f.name}, ${f.course}. ${f.reason}`))) : null, r.left ? odd(r.left) : null);
    if (!lit && fresh.length) { document.body.classList.add('side'); G.home(); }
    if (lit) { const at = stars.slice(0, 400); G.dropLabels('group'); G.arrive(at, shown.flatMap(c => [...c.added, ...c.changed]).filter(f => f.stars.length).map(f => [f.stars[0], f.name])); }
  }

  // ---------- dragging files in
  let depth = 0;
  const over = h('div', { id: 'drop', hidden: true }, h('div', {}, h('h2'), h('p', {}, 'Madad keeps a copy of what you drop.'))); document.body.append(over);
  const carries = e => [...(e.dataTransfer?.types || [])].includes('Files') && !document.body.classList.contains('closed');
  const target = () => aim && state()?.courses.find(c => c.id === aim);
  addEventListener('dragenter', e => { if (!carries(e)) return; e.preventDefault(); depth++; over.querySelector('h2').textContent = target() ? `Add to ${target().name}` : 'Add to Madad'; over.hidden = false; });
  addEventListener('dragover', e => { if (carries(e)) { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; } });
  addEventListener('dragleave', e => { if (carries(e) && --depth <= 0) { depth = 0; over.hidden = true; } });
  addEventListener('drop', async e => {
    if (![...(e.dataTransfer?.types || [])].includes('Files')) return; e.preventDefault(); depth = 0; over.hidden = true; if (document.body.classList.contains('closed')) return;
    const into = target()?.id || '', got = [], plain = [...e.dataTransfer.files], items = [...e.dataTransfer.items].map(i => i.webkitGetAsEntry?.()).filter(Boolean);
    const walk = async (x, at) => {
      if (got.length >= 500) return;
      if (x.isFile) got.push([at + x.name, await new Promise((ok, no) => x.file(ok, no))]);
      else if (x.isDirectory) { const rd = x.createReader(); for (;;) { const some = await new Promise((ok, no) => rd.readEntries(ok, no)); if (!some.length) break; for (const y of some) await walk(y, at + x.name + '/'); } }
    };
    try {
      for (const x of items) await walk(x, '');
      if (!items.length) plain.forEach(f => got.push([f.name, f]));
      const batch = Date.now().toString(36) + Math.random().toString(36).slice(2, 8); let kept = 0;
      for (const [i, [name, f]] of got.entries()) {
        note(`Copying ${i + 1} of ${got.length}`);
        const r = await fetch(`/api/library/drop?batch=${batch}&name=${enc(name)}`, { method: 'POST', headers: { 'X-Madad': '1' }, body: f }), j = await r.json();
        if (!r.ok) note(j.error); else if (j.kept) kept++;
      }
      document.querySelectorAll('.toast').forEach(t => t.remove());
      if (!kept) return note('Madad can\'t read that. It takes PDF, PowerPoint, Word, Excel, images, text and zips.');
      leave(() => send(into, { batch }).catch(x => note(x.message)));
    } catch (x) { note(x.message || 'Those files could not be read.'); }
  });

  return { courses, manage, add, scan, watch, pulse, report, sure, aim: id => { aim = id; }, onLeave: f => { leave = f; }, reset: () => { aim = ''; } };
}
