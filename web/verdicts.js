'use strict';
// Saves a judgement of a CPU move. scripts/review_server.py appends it to
// data/review/verdicts.jsonl; on a plain static server it stays in this browser.
export async function saveVerdict(v) {
  const entry = { ...v, time: new Date().toISOString() };
  try {
    const r = await fetch('./verdict', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(entry),
    });
    if (r.ok) return 'Saved.';
  } catch { /* no review server: keep it locally */ }
  try {
    const all = JSON.parse(localStorage.getItem('big2-verdicts') ?? '[]');
    all.push({ ...entry, info: null });
    localStorage.setItem('big2-verdicts', JSON.stringify(all));
    return 'Saved in this browser only.';
  } catch {
    return 'Could not save this one.';
  }
}
