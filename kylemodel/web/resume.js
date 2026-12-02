// The plain version of the site (resume.html, 2026-12-02): content.js as a simple, printable page, for visitors who skip the
// 3D (the loading screen's link) or whose device cannot run it. No three.js. Same content, same safe helpers as the 3D menu
// (portfolio_ui.js: text only, never HTML; links limited to http(s), mailto, tel and relative paths). Images are left out:
// this page is the quick read. Order: about, experience, projects, education, skills; empty parts are skipped.
// (no static imports or top-level await: older browsers, the ones the no-WebGL fallback sends here, still run it)
let el, str, arr, safeUrl;

const DEFAULT_LABELS = { portfolio: 'Projects', experience: 'Experience', education: 'Education' };

function link(label, url) {
  const u = safeUrl(url);
  if (!u) return null;
  const external = !/^(mailto|tel):/i.test(u) && /^https?:/i.test(u);
  return el('a', '', { href: u, text: str(label) || u, target: external ? '_blank' : null, rel: external ? 'noopener noreferrer' : null });
}
function links(list) {
  const items = arr(list).map((l) => link(l?.label, l?.url)).filter(Boolean);
  return items.length ? el('div', 'links', {}, items) : null;
}
function bullets(list) {
  const items = arr(list).map(str).filter(Boolean);
  return items.length ? el('ul', '', {}, items.map((t) => el('li', '', { text: t }))) : null;
}
function chips(list, label = '') {
  const items = arr(list).map(str).filter(Boolean);
  if (!items.length) return null;
  const ul = el('ul', 'chips', { 'aria-label': label || 'Tags' }, items.map((t) => el('li', '', { text: t })));
  return label ? [el('p', 'label', { text: label }), ul] : ul;
}
const para = (t, cls = '') => (str(t) ? el('p', cls, { text: str(t) }) : null);
function section(title, ...kids) {
  const body = kids.flat(Infinity).filter(Boolean);
  return body.length ? el('section', '', { 'aria-label': title }, el('h2', '', { text: title }), body) : null;
}
function entry(head, sub, dates, ...rest) {
  if (!str(head) && !str(sub)) return null;
  return el('article', 'entry', {},
    el('div', 'entry-head', {}, el('h3', '', { text: str(head) || str(sub) }), str(dates) ? el('span', 'dates', { text: str(dates) }) : null),
    str(head) && str(sub) ? el('p', 'sub', { text: str(sub) }) : null,
    rest);
}
const join = (...parts) => parts.map(str).filter(Boolean).join(' · ');

function render(c) {
  const T = c.title || {};
  const info = c.info || {};
  const name = str(T.name) || 'Kyle Salgado';
  const labels = { ...DEFAULT_LABELS };
  for (const m of arr(c.menu)) {
    const id = str(m?.id).toLowerCase();
    if (id in labels && str(m.label)) labels[id] = str(m.label);
  }

  document.title = `${name} · Résumé`;
  document.getElementById('name').textContent = name;
  const tag = document.getElementById('tagline');
  tag.textContent = str(T.tagline);
  tag.hidden = !str(T.tagline);

  // contact: the details that are links (email, phone, site), then the links (GitHub, LinkedIn, a resume PDF)
  const details = arr(info.details).filter((d) => str(d?.label) || str(d?.value));
  const contact = [
    ...details.filter((d) => safeUrl(d.url)).map((d) => link(str(d.value) || str(d.label), d.url)),
    ...arr(info.links).map((l) => link(l?.label, l?.url)),
  ].filter(Boolean);
  document.getElementById('contact').replaceChildren(...contact.map((a) => el('li', '', {}, a)));
  const plainDetails = details.filter((d) => !safeUrl(d.url) && str(d.value));

  const P = c.portfolio || {}, X = c.experience || {}, E = c.education || {};
  const parts = [
    section('About',
      para(info.headline, 'headline'),
      arr(info.about).map((t) => para(t)),
      plainDetails.length ? el('dl', 'skills', {}, plainDetails.map((d) => [el('dt', '', { text: str(d.label) }), el('dd', '', { text: str(d.value) })])) : null),
    section(labels.experience, para(X.intro), arr(X.jobs).map((j) => entry(j?.role, join(j?.organization, j?.location), j?.dates,
      bullets(j?.points), chips(j?.tags), links(j?.links)))),
    section(labels.portfolio, para(P.intro), arr(P.projects).map((p) => entry(p?.title, str(p?.subtitle), p?.dates,
      para(p?.description), bullets(p?.highlights), chips(p?.tags), links(p?.links)))),
    section(labels.education, para(E.intro), arr(E.schools).map((s) => entry(s?.school, join(s?.degree, s?.location), s?.dates,
      para(s?.gpa, 'sub'), bullets(s?.points), chips(s?.coursework, 'Coursework'), links(s?.links)))),
  ];
  const skills = arr(info.skills).map((g) => ({ group: str(g?.group), items: arr(g?.items).map(str).filter(Boolean) })).filter((g) => g.items.length);
  if (skills.length) {
    parts.push(section('Skills', el('dl', 'skills', {}, skills.map((g) => [el('dt', '', { text: g.group || 'Skills' }), el('dd', '', { text: g.items.join(', ') })]))));
  }
  const main = document.getElementById('main');
  const shown = parts.filter(Boolean);
  main.replaceChildren(...(shown.length ? shown : [el('p', 'note', { text: 'Nothing here yet: fill in content.js.' })]));
}

Promise.all([import('./portfolio_ui.js'), import('./content.js')]).then(([ui, content]) => {
  ({ el, str, arr, safeUrl } = ui);
  render(content.default || {});
}).catch((err) => {
  console.error(err);
  const note = document.createElement('p');
  note.className = 'note';
  note.textContent = `This page could not be shown: ${err?.message || err} (check content.js).`;
  document.getElementById('main').replaceChildren(note);
}).finally(() => { window.__resumeShown = true; });
