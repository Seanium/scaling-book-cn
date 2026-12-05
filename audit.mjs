import fs from 'node:fs';
import path from 'node:path';
import { CHAPTERS } from './build.mjs';

const ROOT = process.cwd();

function stats(text) {
  const figs = [...text.matchAll(/\{%\s*include\s+figure\.liquid\s+[\s\S]*?path="([^"]+)"[\s\S]*?%\}/g)].map(m => m[1]);
  const details = (text.match(/\{%\s*details\b/g) || []).length;
  const enddetails = (text.match(/\{%\s*enddetails\s*%\}/g) || []).length;
  const footnotes = (text.match(/<d-footnote>/g) || []).length;
  const endfootnotes = (text.match(/<\/d-footnote>/g) || []).length;
  const cites = (text.match(/<d-cite\b/g) || []).length;
  const iframes = (text.match(/<iframe\b/g) || []).length;
  const codeFences = Math.floor((text.match(/^```/gm) || []).length / 2);
  const displayMath =
    (text.match(/\$\$[\s\S]*?\$\$/g) || []).length +
    (text.match(/\\\[[\s\S]*?\\\]/g) || []).length +
    (text.match(/\\begin\{(equation\*?|align\*?)\}/g) || []).length;
  return { figs, details, enddetails, footnotes, endfootnotes, cites, iframes, codeFences, displayMath, chars: text.length };
}

let hasError = false;
console.log('Chapter'.padEnd(22), 'Figs', 'Dtls', 'Fns', 'Cite', 'Frm', 'Code', 'Math', 'Status');
console.log('-'.repeat(86));

for (const ch of CHAPTERS) {
  const upPath = path.join(ROOT, 'upstream', ch.file);
  const cnPath = path.join(ROOT, 'content', ch.file);
  if (!fs.existsSync(cnPath)) {
    console.log(ch.file.padEnd(22), 'MISSING');
    hasError = true;
    continue;
  }
  const u = stats(fs.readFileSync(upPath, 'utf8'));
  const c = stats(fs.readFileSync(cnPath, 'utf8'));
  const issues = [];
  if (c.figs.length !== u.figs.length) issues.push(`figs ${c.figs.length}/${u.figs.length}`);
  for (const fp of c.figs) {
    const full = path.join(ROOT, 'docs', fp.replace(/^\/+/, ''));
    if (!fs.existsSync(full)) issues.push(`missing asset ${fp}`);
  }
  if (c.details !== u.details || c.details !== c.enddetails) issues.push(`details ${c.details}/${u.details} (end:${c.enddetails})`);
  if (c.footnotes !== u.footnotes || c.footnotes !== c.endfootnotes) issues.push(`fn ${c.footnotes}/${u.footnotes} (end:${c.endfootnotes})`);
  if (c.cites !== u.cites) issues.push(`cites ${c.cites}/${u.cites}`);
  if (c.iframes !== u.iframes) issues.push(`iframes ${c.iframes}/${u.iframes}`);
  if (c.codeFences < u.codeFences) issues.push(`code ${c.codeFences}/${u.codeFences}`);
  if (c.displayMath < Math.floor(u.displayMath * 0.85)) issues.push(`displayMath ${c.displayMath}/${u.displayMath}`);

  const ok = issues.length === 0;
  if (!ok) hasError = true;
  console.log(
    ch.file.padEnd(22),
    `${c.figs.length}/${u.figs.length}`.padEnd(5),
    `${c.details}/${u.details}`.padEnd(5),
    `${c.footnotes}/${u.footnotes}`.padEnd(4),
    `${c.cites}/${u.cites}`.padEnd(5),
    `${c.iframes}/${u.iframes}`.padEnd(4),
    `${c.codeFences}/${u.codeFences}`.padEnd(5),
    `${c.displayMath}/${u.displayMath}`.padEnd(5),
    ok ? 'PASS' : 'WARN: ' + issues.join('; ')
  );
}

process.exitCode = hasError ? 1 : 0;
