// The Desk: Madad's study room. Shows what brain/desk.py decides; keeps no logic of its own.
// Formulas in some books come out as codes like /H11005; such a page is shown as the page itself.
const BROKEN = /\/H\d{4,5}/;
export function makeDesk({ here, h, api, state, G, show, fail, working, go, startMistakes, extra }) {
  const STEPS = [['warm', 'Warm up'], ['read', 'Read'], ['recall', 'Recall'], ['check', 'Check']];
  const root = h('section', { id: 'desk', hidden: true }); document.body.append(root);
  const keep = (k, d) => { try { return JSON.parse(localStorage.getItem('desk.' + k)) ?? d; } catch { return d; } };
  const put = (k, v) => { try { localStorage.setItem('desk.' + k, JSON.stringify(v)); } catch { } };
  const $ = s => root.querySelector(s), plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;
  let d, step, at, before, found, score, seconds, running, clock, lastMove, reading, view = keep('view', 'page'), tool = 'ask', run = 0;

  // ---- today: the front door, in the side panel
  async function today() {
    G.clearHits(); G.home(); show(h('h2', {}, 'Today'), working('Looking at what you know')); let t;
    try { t = await api('today'); } catch (e) { return show(fail(e)); }
    if (here() !== 'study') return;
    paintToday(t);
  }
  function paintToday(t) {
    const set = async b => { try { paintToday(await api('desk/settings', b)); } catch (e) { show(fail(e), h('button.solid', { onclick: today }, 'Back')); } };
    const first = t.tasks[0];
    const start = x => x.kind === 'mistakes' ? startMistakes() : open(x.stop || x.topic);
    const name = x => x.kind === 'mistakes' ? 'Fix your mistakes' : x.name;
    const most = Math.max(30, ...t.week.map(w => w.minutes));
    show(h('p.small', {}, new Date().toLocaleDateString('en-GB', { weekday: 'long', day: 'numeric', month: 'long' }) + (t.spent ? `, ${plural(t.spent, 'minute')} studied` : '')),
      first ? h('div.first', {}, h('b', {}, name(first)), h('p', {}, `${first.course_name ? first.course_name + '. ' : ''}${first.why}.`), h('button.solid', { onclick: () => start(first) }, `Start, ${first.minutes} min`)) : h('div.first', {}, h('b', {}, t.spent ? 'You have done enough for today' : 'Nothing is due today'), h('p', {}, 'Go further whenever you like.'), h('button.solid', { onclick: pick }, 'Choose something')),
      t.tasks.length > 1 && h('h3', {}, 'Then'), t.tasks.length > 1 && h('div.list', {}, t.tasks.slice(1).map(x => h('button', { onclick: () => start(x) }, h('b', {}, name(x)), h('span', {}, `${x.minutes} min`), h('span', {}, x.why)))),
      t.done.length && h('p.small', {}, 'Done today: ' + [...new Set(t.done)].join(', ') + '.'),
      h('div.list', {}, h('button', { onclick: pick }, h('b', {}, 'A whole course, start to end'))),
      extra?.(), h('details.odd', {}, h('summary', {}, `${t.minutes} minutes a day`), h('div.seg', { role: 'group', 'aria-label': 'Minutes a day' }, [20, 40, 60, 90, 120].map(n => h('button', { 'aria-pressed': String(n === t.minutes), onclick: () => set({ minutes: n }) }, n))), t.week.some(w => w.minutes) && h('div.week', { role: 'img', 'aria-label': t.week.map(w => `${w.day} ${w.minutes} minutes`).join(', ') }, t.week.map(w => h('div', { title: plural(w.minutes, 'minute') }, h('i', { style: `--h:${100 * w.minutes / most}%` }), h('span', {}, w.day))))),
      h('details.odd', {}, h('summary', {}, 'Exam dates'), t.exams.map(x => h('label.exam', {}, h('span', {}, x.name, x.days != null && h('span.small', {}, x.days === 0 ? ' today' : ` in ${plural(x.days, 'day')}`)), h('input.field', { type: 'date', value: x.date || '', onchange: e => set({ exam: { course: x.course, date: e.target.value } }) })))));
  }
  function pick() {
    const S = state(), on = new Set();
    const foot = h('div.row.foot', { hidden: true });
    const paintFoot = () => {
      foot.hidden = !on.size; const one = [...on][0];
      foot.replaceChildren(...[h('button.solid', { onclick: () => way({ course: '', topics: [...on] }) }, on.size === 1 ? 'Start to end' : `Make a path from ${on.size} topics`), on.size === 1 && h('button.quiet', { onclick: () => open(one) }, 'One short session')].filter(Boolean));
    };
    const topic = k => h('button', { 'aria-pressed': 'false', onclick: e => { const is = on.delete(k.id) ? false : !!on.add(k.id); e.currentTarget.setAttribute('aria-pressed', String(is)); paintFoot(); } }, h('b', {}, k.name));
    G.clearHits();
    show(h('button.back', { onclick: today }, 'Study'), h('h2', {}, 'From start to end'), h('p', {}, 'Open a course, then take all of it or only some topics.'),
      S.terms.map(t => [S.terms.length > 1 && h('h3', {}, t || 'Other courses'), ...S.courses.filter(c => (c.term || '') === t).map(c => h('details.odd', {}, h('summary', {}, c.name), h('button.solid', { onclick: () => way({ course: c.id, topics: [] }) }, 'The whole course'), h('div.list.ticks', {}, S.constellations.filter(k => k.course === c.id).sort((a, b) => b.size - a.size).map(topic))))]),
      foot);
  }

  // ---- opening and leaving
  let road = { course: '', topics: [] };
  const query = r => `path?course=${encodeURIComponent(r.course)}&topics=${r.topics.join()}`;
  let home = null;
  async function way(r, then) {
    if (then !== undefined || r !== road) home = then || null; road = r; show(h('h2', {}, 'Putting it in order'), working('Reading the dates and numbers on your files'));
    try { paintWay(await api(query(r)), true); } catch (e) { show(fail(e), h('button.quiet', { onclick: pick }, 'Back')); }
  }
  let editing = false;
  function paintWay(j, fresh) {
    if (fresh) { editing = false; if (j.course) G.focusCourse(j.course); else G.home(); G.trail(j.stops.map(s => s.star)); }
    const ask = (a, b) => async () => { try { paintWay(await api('desk/' + a, { course: road.course, topics: road.topics, ...b })); } catch (e) { show(fail(e), h('button.quiet', { onclick: () => way(road) }, 'Back')); } };
    const each = j.days ? Math.ceil(j.left / j.days) : 0, done = j.stops.filter(s => s.done).length;
    const pace = !j.left ? 'You have reached the end.' : j.days === 0 ? `${plural(j.left, 'stop')} left, and the exam is today.` : j.days ? `${plural(j.left, 'stop')} left and ${plural(j.days, 'day')} to the exam: ${each} a day.` : `${plural(j.stops.length, 'stop')}, ${done} done. About ${Math.max(1, Math.round(j.stops.filter(s => !s.done && !s.skipped).reduce((n, s) => n + s.minutes, 0) / 60))} hours left.`;
    const go1 = async s => { try { if (!j.following) await api('desk/follow', road); } catch { /* the stop still opens */ } open(s.ref, () => { const r = road, t = home; go('study').then(() => way(r, t)); }); };
    const sub = s => [s.skipped ? 'skipped' : `${s.minutes} min`, plural(s.own, 'page'), s.book && `${s.book} from the book`, s.practice.length && `${s.practice.length} to practise`].filter(Boolean).join(', ');
    show(h('button.back', { onclick: () => { G.clearHits(); home ? home() : today(); } }, home ? state().courses.find(c => c.id === j.course)?.name || 'Back' : 'Study'), h('h2', {}, j.name), j.stops.length ? h('p', {}, pace) : h('p', {}, 'Madad found nothing here to put in order.'), j.missing && h('p.gap', {}, `You may be missing ${j.missing}.`),
      j.next && h('button.solid', { onclick: () => go1(j.next) }, done ? 'Continue' : 'Start'),
      h('ol.path', {}, j.stops.map((s, i) => h('li', { className: s.done ? 'was' : s.skipped ? 'off' : j.next && s.ref === j.next.ref ? 'now' : '' },
        h('button', { onclick: () => go1(s), 'aria-current': j.next && s.ref === j.next.ref ? 'step' : 'false' }, h('b', {}, s.title), h('span.small', {}, sub(s))),
        editing && h('div.row', {}, h('button.quiet', { onclick: ask('skip', { id: s.id }) }, s.skipped ? 'Put back' : 'Skip'), j.course && i > 0 && h('button.quiet', { onclick: ask('earlier', { id: s.id }) }, 'Earlier'))))),
      h('p.small', {}, 'Madad guessed this order from your folders and file names.'),
      h('div.row', {}, h('button.quiet', { onclick: () => { editing = !editing; paintWay(j); } }, editing ? 'Done' : 'Change the order')));
  }
  let back = null;
  // Any file, start to end: the same desk without the questions.
  async function readFile(star, then) {
    show(h('h2', {}, 'Opening it'), working('Finding the page'));
    try { const j = await api('reader/' + star); back = then || null; seat(j); at = j.at; step = 'read'; paint(); } catch (e) { show(fail(e), h('button.quiet', { onclick: () => go('explore') }, 'Back')); }
  }
  async function open(topic, then) {
    back = then || null;
    show(h('h2', {}, 'Setting up your desk'), working('Choosing the pages that matter'));
    try { seat(await api((typeof topic === 'string' ? 'stop/' : 'desk/') + topic)); } catch (e) { return show(fail(e)); }
  }
  function seat(j) {
    d = j; clearInterval(clock); removeEventListener('keydown', keys);
    at = Math.max(0, d.pages.findIndex(p => !p.read)); before = ''; found = null; score = { right: 0, asked: 0 };
    reading = d.pages.slice(); seconds = 0; running = true; lastMove = Date.now(); step = 'warm';
    root.className = keep('night', false) ? 'night' : ''; root.style.setProperty('--size', keep('size', 19) + 'px');
    root.replaceChildren(
      h('div.bar-top', {}, h('div.who', {}, h('b', {}, d.name), h('span.small', {}, d.course_name)), h('p.hush', { role: 'status' }),
        h('div.row', {}, h('button.clock', { title: 'Pause or continue', onclick: () => { running = !running; tick(0); } }), h('button.quiet.hushable', { title: 'F', onclick: focus }, 'Focus'), h('button.quiet', { title: 'Esc', onclick: () => leave() }, 'Leave'))),
      h('nav.rail', { 'aria-label': 'Session' }), h('main.sheet'), h('aside.tools'));
    root.hidden = false; document.body.classList.add('desk'); setTimeout(() => root.classList.add('on'), 30);
    setTimeout(() => { if (!root.hidden) G.rest(); }, 900);
    clearInterval(clock); clock = setInterval(() => tick(1), 1000); tick(0);
    addEventListener('keydown', keys); ['pointermove', 'keydown', 'wheel'].forEach(e => root.addEventListener(e, moved, { passive: true }));
    paint();
  }
  const moved = () => { lastMove = Date.now(); };
  function tick(n) {
    const away = document.hidden || Date.now() - lastMove > 180000;
    if (n && running && !away && step !== 'done') seconds++;
    const c = $('.clock'); if (!c) return;
    c.textContent = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`; c.classList.toggle('off', !running || away);
    if (n && running && seconds === 1500) hush('25 minutes. Stand up, look far away, come back in five.');
  }
  let hushing;
  function hush(t, ms = 9000) { const p = $('.hush'); if (!p) return; p.textContent = t; p.classList.add('on'); clearTimeout(hushing); hushing = setTimeout(() => p.classList.remove('on'), ms); }
  function focus() { root.classList.toggle('focus'); if (root.classList.contains('focus')) hush('Press F to bring everything back.', 3500); }
  function keys(e) {
    if (e.key === 'Escape') { if ($('.pop')) return $('.pop').remove(); if (document.querySelector('#bar')) return; if (root.classList.contains('focus')) return focus(); return leave(); }
    if (/INPUT|TEXTAREA|SELECT/.test(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key.toLowerCase() === 'f') focus();
    else if (step === 'read' && e.key === 'ArrowRight') turn(1); else if (step === 'read' && e.key === 'ArrowLeft') turn(-1);
  }
  async function leave(then) {
    hushVoice(); saveNote(true); run++; asking++; clearInterval(clock); removeEventListener('keydown', keys);
    if (step !== 'done' && seconds >= 60) { try { await finish(false); } catch { /* the minutes are lost, nothing else */ } }
    G.wake(); root.classList.remove('on'); document.body.classList.remove('desk');
    if (typeof then !== 'function') { then = back; back = null; }
    if (then) { root.hidden = true; root.replaceChildren(); return then(); }
    setTimeout(() => { if (!document.body.classList.contains('desk')) { root.hidden = true; root.replaceChildren(); } }, 450); go('study');
  }
  const finish = complete => api('desk/finish', { topic: d.topic, minutes: seconds / 60, covered: found?.covered || 0, of: found?.ideas.length || 0, ...score, complete, stop: d.stop });

  // ---- the rail and the sheet
  function paint() {
    $('.pop')?.remove(); run++; hushVoice(); root.dataset.step = step;
    const now = STEPS.findIndex(s => s[0] === step);
    $('.rail').replaceChildren(d.reader ? '' : h('ol.steps', {}, STEPS.map(([k, t], i) => h('li', { className: i < now || step === 'done' ? 'was' : i === now ? 'now' : '' }, h('button', { disabled: step === 'done', 'aria-current': i === now ? 'step' : 'false', onclick: () => { step = k; paint(); } }, t)))),
      step === 'read' ? h('div.pages', {}, h('p.small', {}, `${plural(d.pages.length, 'page')}, about ${plural(d.minutes, 'minute')}`),
        reading.map((p, i) => h('button', { className: (i === at ? 'now ' : '') + (p.read ? 'was' : ''), title: p.file, onclick: () => { at = i; paint(); } }, h('span', {}, p.where), h('span.small', {}, p.file))),
        reading.length < d.every.length && h('button.more', { onclick: more }, d.reader ? 'More pages' : `Everything in this topic (${d.every.length})`)) : '');
    ({ warm, read, recall, check, done })[step](); $('.sheet').scrollTop = 0; tools();
  }
  async function more() {
    const have = new Set(reading.map(p => p.star)), next = d.every.filter(s => !have.has(s) && (!d.reader || s > reading.at(-1).star)).slice(0, 20);
    try { reading.push(...await Promise.all(next.map(s => api('page/' + s)))); paint(); } catch (e) { hush(e.message); }
  }
  const paper = (...k) => $('.sheet').replaceChildren(...k.flat(2).filter(Boolean));
  function write(title, sub, value, button, next, skip) {
    const box = h('textarea', { placeholder: 'Write in your own words', value, 'aria-label': title, spellcheck: false });
    paper(h('div.paper.write', {}, h('h2', {}, title), h('p', {}, sub), box, h('div.row', {}, h('button.ink', { onclick: () => next(box.value) }, button), skip && h('button.plain', { onclick: () => next('') }, skip))));
    setTimeout(() => box.focus({ preventScroll: true }), 350); return box;
  }
  function warm() { write(`What do you already know ${d.stop ? 'from' : 'about'} ${d.name}?`, 'Two minutes. Guess if you have to. Being wrong first makes the reading stick.', before, 'Start reading', t => { before = t; step = 'read'; paint(); }, 'Skip'); }

  // ---- reading
  function read() {
    const p = reading[at]; if (!p) return paper(h('div.paper', {}, h('h2', {}, 'No pages here'), h('p', {}, 'This topic has nothing Madad can show. Choose another one.')));
    const asPage = (view === 'page' || (view !== 'text!' && BROKEN.test(p.text))) && p.doc && !(p.doc === 'office' && noSlides.has(p.file)), seg = p.doc && h('div.seg.small-seg', {}, [['page', 'Page'], ['text', 'Text']].map(([k, t]) => h('button', { 'aria-pressed': String((asPage ? 'page' : 'text') === k), onclick: () => { put('view', k); view = k === 'text' && BROKEN.test(p.text) ? 'text!' : k; paint(); } }, t)));
    const size = n => { const v = Math.min(28, Math.max(15, keep('size', 19) + n)); put('size', v); root.style.setProperty('--size', v + 'px'); };
    const n = /^(?:page|slide)\s+(\d+)/i.exec(p.where)?.[1] || 1;
    const body = asPage ? (p.doc === 'pdf' ? h('iframe', { src: `/api/file/${p.star}#page=${n}&view=FitH&toolbar=0&navpanes=0`, title: `${p.file}, ${p.where}` }) : p.doc === 'office' ? slides(p, n) : h('img', { src: `/api/file/${p.star}`, alt: `${p.file}, ${p.where}` }))
      : h('article', { onmouseup: () => setTimeout(() => choose(p), 0) }, lines(p));
    paper(h('div.paper.page' + (asPage ? '.full' : ''), {},
      h('div.page-top', {}, h('span', { title: p.file }, `${p.file}, ${p.where}`), h('div.row', {}, seg, !asPage && [canSpeak() && h('button.plain', { onclick: e => speak(p.text, e.currentTarget) }, 'Listen'), h('button.plain', { title: 'Smaller text', onclick: () => size(-1) }, 'A−'), h('button.plain', { title: 'Larger text', onclick: () => size(1) }, 'A+'), h('button.plain', { onclick: () => { root.classList.toggle('night'); put('night', root.classList.contains('night')); } }, 'Night')])),
      body, h('div.page-end', {}, h('button.plain', { disabled: at === 0, onclick: () => turn(-1) }, 'Back'), h('span', {}, `${at + 1} of ${reading.length}`),
        h('button.ink', { onclick: () => turn(1) }, at < reading.length - 1 ? 'Next' : d.reader ? 'Finish' : 'Close the book'))));
  }
  function turn(by) {
    const p = reading[at];
    if (by > 0 && p && !p.read) { p.read = true; api('desk/read', { star: p.star }).catch(() => { }); }
    if (at + by < 0) return; if (at + by >= reading.length) { if (d.reader) return d.every.at(-1) > reading.at(-1).star ? more().then(() => { if (at + 1 < reading.length) { at++; paint(); } }) : leave(); step = 'recall'; return paint(); }
    at += by; paint();
  }
  // The real slides, made from a copy by the student's own PowerPoint or Word.
  const noSlides = new Set();
  function slides(p, n) {
    const me = run, box = h('div.slides', {}, working('Getting the real pages. The first time takes a few seconds.'));
    (async () => {
      for (let i = 0; i < 150 && me === run; i++) {
        let s = 'failed'; try { s = (await api(`pages/${p.star}?ask=1`)).state; } catch { /* shown as text */ }
        if (me !== run) return;
        if (s === 'ready') return box.replaceChildren(h('iframe', { src: `/api/pages/${p.star}#page=${n}&view=Fit&toolbar=0&navpanes=0`, title: `${p.file}, ${p.where}` }));
        if (s === 'failed') { noSlides.add(p.file); hush('Madad could not draw those pages, so here is the text.'); return paint(); }
        await new Promise(r => setTimeout(r, 900));
      }
    })();
    return box;
  }
  // Reading aloud: only voices on this computer, so nothing is sent anywhere.
  const voice = () => window.speechSynthesis?.getVoices().find(v => v.localService && v.lang.startsWith('en'));
  const canSpeak = () => !!voice(); window.speechSynthesis?.getVoices();
  let speaking = null;
  function hushVoice() { if (speaking) { speaking = null; speechSynthesis.cancel(); } }
  function speak(text, b) {
    if (speaking) { hushVoice(); b.textContent = 'Listen'; return; }
    const parts = text.match(/[^.!?\n]+[.!?]*/g) || [], token = speaking = {}; b.textContent = 'Stop';
    const say = i => { if (speaking !== token) return; if (i >= parts.length) { speaking = null; b.textContent = 'Listen'; return; } const u = new SpeechSynthesisUtterance(parts[i]); u.voice = voice(); u.onend = () => say(i + 1); u.onerror = () => { if (speaking === token) { speaking = null; b.textContent = 'Listen'; } }; speechSynthesis.speak(u); moved(); };
    say(0);
  }
  // Text lines with the student's highlights painted in. Text only, never HTML.
  function lines(p) {
    const bits = p.marks.flatMap(q => q.split('\n').map(b => ({ b: b.trim(), q }))).filter(x => x.b);
    const drop = async q => { try { Object.assign(p, await api('desk/mark', { star: p.star, quote: q, remove: true })); paint(); } catch (e) { hush(e.message); } };
    return p.text.split('\n').map(line => {
      const spots = bits.map(x => ({ ...x, i: line.indexOf(x.b) })).filter(x => x.i >= 0).sort((a, b) => a.i - b.i), out = []; let i = 0;
      for (const s of spots) { if (s.i < i) continue; out.push(line.slice(i, s.i), h('mark', { title: 'Click to remove', onclick: () => drop(s.q) }, s.b)); i = s.i + s.b.length; }
      return h('p', {}, ...out, line.slice(i));
    });
  }
  function choose(p) {
    $('.pop')?.remove(); const sel = getSelection(), q = sel.toString().replace(/\s*\n\s*/g, '\n').trim(); if (q.length < 3 || !sel.rangeCount) return;
    const r = sel.getRangeAt(0).getBoundingClientRect(), pop = h('div.pop', { style: `left:${Math.min(innerWidth - 200, Math.max(200, r.left + r.width / 2))}px;top:${Math.max(70, r.top - 52)}px` },
      h('button', { onclick: async () => { try { const top = $('.sheet').scrollTop; Object.assign(p, await api('desk/mark', { star: p.star, quote: q })); paint(); $('.sheet').scrollTop = top; } catch (x) { hush(x.message); } } }, 'Highlight'),
      h('button', { onclick: () => { pop.remove(); tool = 'ask'; tools(); ask(q.length > 120 ? `Explain this: ${q.slice(0, 300)}` : `What does "${q}" mean?`); } }, 'Ask about it'),
      h('button', { onclick: () => card(p, q, pop) }, 'Make a card'));
    root.append(pop);
  }
  function card(p, q, pop) {
    const f = h('input.field', { placeholder: 'Question for the front', maxLength: 160, 'aria-label': 'Front of the card' });
    pop.replaceChildren(h('form', { onsubmit: async e => { e.preventDefault(); if (!f.value.trim()) return; try { await api('desk/card', { star: p.star, front: f.value, back: q }); pop.remove(); hush('Saved. It will come up when you review.', 3000); } catch (x) { hush(x.message); } } }, f, h('button.solid', {}, 'Save'))); f.focus();
  }

  // ---- the tools beside the page
  let noteTimer, noteBox, answers, asking = 0;
  function saveNote(now) {
    clearTimeout(noteTimer); if (!noteBox || noteBox.value === d.notes) return;
    const text = noteBox.value, topic = d.topic, send = () => { d.notes = text; api('desk/note', { topic, text }).catch(e => hush('Not saved: ' + e.message)); };
    if (now) send(); else noteTimer = setTimeout(send, 700);
  }
  function tools() {
    const box = $('.tools'); saveNote(true); noteBox = null; if (step !== 'read') return box.replaceChildren();
    const seg = h('div.seg', {}, [['ask', 'Ask'], ['notes', 'Notes'], ['words', 'Words']].map(([k, t]) => h('button', { 'aria-pressed': String(tool === k), onclick: () => { tool = k; tools(); } }, t)));
    if (tool === 'notes') { noteBox = h('textarea.notes', { placeholder: `Your notes on ${d.name}. Saved as you type.`, value: d.notes, 'aria-label': 'Notes', oninput: () => saveNote() }); return box.replaceChildren(seg, noteBox); }
    if (tool === 'words' && !d.words) {
      const mine = d; box.replaceChildren(seg, working('Finding the definitions'));
      api('topic/' + d.topic).then(t => { mine.words = t.definitions; }, e => { mine.words = []; hush(e.message); }).then(() => { if (d === mine && tool === 'words') tools(); });
      return;
    }
    if (tool === 'words') return box.replaceChildren(seg, d.words.length ? h('dl.terms', {}, d.words.flatMap(w => [h('dt', {}, w.term), h('dd', {}, w.text + '.')])) : h('p.small', {}, 'Madad found no clear definitions in this topic.'));
    const q = h('input.field', { placeholder: `Ask about ${d.course_name}`, maxLength: 400, 'aria-label': 'Your question' });
    if (answers?.dataset.topic !== String(d.topic)) { answers = h('div.answers', {}, h('p.small', {}, 'Select any sentence on the page to ask about it, highlight it, or turn it into a card.')); answers.dataset.topic = d.topic; }
    box.replaceChildren(seg, h('form', { onsubmit: e => { e.preventDefault(); const t = q.value.trim(); if (t) { q.value = ''; ask(t); } } }, q), answers);
  }
  async function ask(q) {
    const id = ++asking, out = h('div.answer', {}, h('b', {}, q)), status = working('Reading your notes'); out.append(status);
    if (!answers.querySelector('.answer')) answers.replaceChildren(); answers.prepend(out); let hits = [], held = 0;
    const add = (...k) => status.before(...k);
    try {
      const r = await fetch('/api/ask', { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Madad': '1' }, body: JSON.stringify({ q, style: 'explain', course: d.course }) });
      const rd = r.body.pipeThrough(new TextDecoderStream()).getReader(); let buf = '';
      for (;;) {
        const { value, done } = await rd.read(); if (id !== asking || root.hidden) { rd.cancel(); break; } if (done) break; buf += value;
        const ls = buf.split('\n'); buf = ls.pop();
        for (const l of ls.filter(Boolean)) {
          const e = JSON.parse(l);
          if (e.type === 'sources') hits = e.hits;
          else if (e.type === 'claim' || e.type === 'hint') { const s = e.type === 'claim' && hits[e.passage ?? 0]; add(h('div.claim', {}, e.text, s && h('button', { onclick: () => jump(s.star) }, `${s.file}, ${s.where}`))); }
          else if (e.type === 'held') held++;
          else if (e.type === 'refuse' || e.type === 'error') add(h('p.ink', {}, e.text));
        }
      }
      if (held) add(h('p.small', {}, `${plural(held, 'sentence')} held back: your notes don't support ${held === 1 ? 'it' : 'them'}.`));
    } catch (e) { add(fail(e)); }
    status.remove();
  }
  async function jump(star) {
    let i = reading.findIndex(p => p.star === star);
    if (i < 0) try { reading.splice(at + 1, 0, await api('page/' + star)); i = at + 1; } catch (e) { return hush(e.message); }
    at = i; step = 'read'; paint();
  }

  // ---- recall: the page is gone
  function recall() {
    if (found) return showRecall();
    write('Close the book. What do you remember?', 'Write every idea you can, in any order. This is the part that makes it stay.', '', 'Show me what I missed', async t => {
      if (!t.trim()) return hush('Write at least one thing. Anything.', 3000);
      const me = run; paper(h('div.paper', {}, working('Comparing your words with your notes')));
      try { const r = await api('desk/recall', { topic: d.topic, stop: d.stop, text: t, before }); if (me !== run) return; found = r; showRecall(); } catch (e) { if (me === run) paper(h('div.paper', {}, fail(e), h('button.ink', { onclick: paint }, 'Try again'))); }
    });
  }
  function showRecall() {
    const page = x => x.star >= 0 && h('button.plain', { onclick: () => jump(x.star) }, `${x.file}, ${x.where}`);
    const idea = i => h('li.no', {}, h('b', {}, i.term[0].toUpperCase() + i.term.slice(1)), i.text && h('span', {}, i.text), page(i), h('button.plain', { onclick: e => teach(i, e.currentTarget.closest('li')) }, 'Teach it back'));
    const said = x => h('li', { className: x.backed ? 'yes' : 'ask' }, h('span', {}, x.text), x.backed ? page(x) : h('span.small', {}, 'Not found in these pages. Check it yourself.'));
    const miss = found.ideas.filter(i => !i.covered), n = found.ideas.length;
    paper(h('div.paper', {}, h('h2', {}, n ? `You brought back ${found.covered} of ${plural(n, 'idea')}.` : 'Here is what you wrote.'), h('p', {}, `${before.trim() && n ? `Before reading it was ${found.before}. ` : ''}Madad compares meaning and can misjudge. Trust yourself if you know you said it.`),
      found.said.length ? [h('h3', {}, 'What you wrote'), h('ul.ideas', {}, found.said.map(said))] : null, miss.length ? [h('h3', {}, 'You left these out'), h('ul.ideas', {}, miss.map(idea))] : null,
      h('div.row', {}, h('button.ink', { onclick: () => { step = 'check'; paint(); } }, 'Check with questions'), h('button.plain', { onclick: () => { found = null; paint(); } }, 'Try again'))));
  }

  // Teach it back: the student explains, Madad checks the words and asks why.
  function teach(i, li) {
    li.querySelector('.teach')?.remove(); const t = h('textarea', { placeholder: `Explain ${i.term} as if to a friend`, 'aria-label': 'Your explanation', rows: 3 }), out = h('div'), me = run;
    const b = h('button.ink', { onclick: async () => {
      b.disabled = true; out.replaceChildren(working('Listening'));
      try { const r = await api('do/explain', { topic: d.topic, stop: d.stop, term: i.term, text: t.value }); if (me !== run) return;
        out.replaceChildren(h('ul.ideas', {}, r.said.map(x => h('li', { className: x.backed ? 'yes' : 'ask' }, h('span', {}, x.text), h('span.small', {}, x.backed ? `Your notes agree: ${x.file}, ${x.where}` : 'Not found in these pages. Check it yourself.')))), h('p.ink', {}, r.ask));
      } catch (e) { out.replaceChildren(fail(e)); } b.disabled = false; } }, 'Check it');
    li.append(h('div.teach', {}, t, b, out)); t.focus();
  }

  // ---- check: five questions on this topic
  async function check() {
    const me = run; paper(h('div.paper', {}, h('h2', {}, 'Five questions'), working('Choosing them from your notes'))); let qs;
    try { qs = await api(`quiz?n=5&course=${encodeURIComponent(d.course)}&topics=${d.quiz.join()}&stop=${d.stop || ''}`); } catch (e) { if (me === run) paper(h('div.paper', {}, fail(e), h('button.ink', { onclick: paint }, 'Try again'))); return; }
    if (me !== run) return; score = { right: 0, asked: 0 };
    if (!qs.length) return paper(h('div.paper', {}, h('h2', {}, 'No questions for this topic yet'), h('p', {}, 'Madad found nothing here it could ask fairly. Your recall is enough.'), h('button.ink', { onclick: wrap }, 'Finish')));
    let i = 0;
    const next = () => {
      if (me !== run) return; if (i >= qs.length) return wrap();
      const q = qs[i++], opts = h('div.opts'), out = h('div.out'); let busy = false;
      const send = async (a, b) => {
        if (busy) return; busy = true;
        try {
          const r = await api('quiz/answer', { id: q.id, answer: a }); if (me !== run) return; score.asked++; if (r.correct) score.right++;
          opts.querySelectorAll('button').forEach(x => { x.disabled = true; if (x.textContent === r.answer) x.classList.add('right'); else if (x === b) x.classList.add('wrong'); });
          out.replaceChildren(...[h('h3', {}, r.correct ? 'Correct' : r.misconception ? 'Not quite: ' + r.misconception : `The answer is ${r.answer}`), r.explanation && h('p.pre', {}, r.explanation), r.evidence && h('p', {}, r.evidence), h('button.ink', { onclick: next }, i < qs.length ? 'Next' : 'Finish')].filter(Boolean)); out.lastElementChild.focus({ preventScroll: true });
        } catch (e) { busy = false; out.replaceChildren(fail(e)); }
      };
      q.options.forEach(o => opts.append(h('button', { onclick: e => send(o, e.currentTarget) }, o)));
      paper(h('div.paper', {}, h('p', {}, `${i} of ${qs.length}`), h('h3.q.pre', {}, q.question), opts, out));
    };
    next();
  }
  let closing = false;
  async function wrap() {
    if (closing) return; closing = true;
    try { d.after = await finish(true); step = 'done'; paint(); } catch (e) { paper(h('div.paper', {}, fail(e), h('button.ink', { onclick: wrap }, 'Save again'))); }
    closing = false;
  }
  function done() {
    const n = d.stop ? d.after.next && { ref: d.after.next.ref, name: d.after.next.title } : d.after.today.tasks.find(t => t.topic !== null), m = Math.max(1, Math.round(seconds / 60)), back = d.after.again_in_days;
    const row = (t, v) => [h('dt', {}, t), h('dd', {}, v)];
    paper(h('div.paper.end', {}, h('h2', {}, 'Well studied'), h('p', {}, `${plural(m, 'minute')} on ${d.name}.`),
      h('dl', {}, found?.ideas.length ? row('Ideas you recalled', `${found.covered} of ${found.ideas.length}`) : null, score.asked ? row('Questions right', `${score.right} of ${score.asked}`) : null, back ? row('Comes back', back === 1 ? 'tomorrow' : `in ${back} days`) : null),
      back ? h('p', {}, 'The return date is a forecast from your answers, not a promise.') : null,
      d.practice.length ? [h('h3', {}, 'Now practise'), h('div', {}, d.practice.map(p => h('button.plain', { title: 'Opens on your computer', onclick: () => api('open', { star: p.star }).catch(e => hush(e.message)) }, p.title)))] : null,
      h('div.row', {}, h('button.ink', { onclick: () => leave(glow) }, 'See it in your sky'), n && h('button.plain', { onclick: () => leave(() => open(n.ref || n.stop || n.topic)) }, `Next: ${n.name}`))));
  }
  // The room lifts and the topic brightens.
  async function glow() {
    const k = state().constellations[d.topic]; go('explore');
    try { G.setMemory(await api('memory'), 0); G.to('uDay', 0, 0); G.to('uMem', 1, 1400); await G.fly(k.pos, 30, 2200); await new Promise(r => setTimeout(r, 3200)); } catch { /* the sky simply stays as it was */ }
    G.to('uMem', 0, 1400);
  }
  addEventListener('pagehide', () => { if (root.hidden || !d) return; saveNote(true); if (step !== 'done' && seconds >= 60) { finish(false).catch(() => { }); seconds = 0; } });
  return { today, open, way, read: readFile, leave };
}
