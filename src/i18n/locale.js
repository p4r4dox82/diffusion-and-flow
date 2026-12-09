import { useSyncExternalStore } from 'react';
import english from './english.json';
import { patterns } from './patterns.js';

const storageKey = 'diffusion-flow-language';
let language = 'ko';
try { if (localStorage.getItem(storageKey) === 'en') language = 'en'; } catch { /* Storage may be disabled. */ }
const listeners = new Set();
export const getLanguage = () => language;
const subscribe = listener => { listeners.add(listener); return () => listeners.delete(listener); };
export const useLanguage = () => useSyncExternalStore(subscribe, getLanguage, () => 'ko');
export function setLanguage(next) {
  if (!['ko', 'en'].includes(next) || next === language) return;
  language = next;
  document.documentElement.lang = next;
  document.title = next === 'en' ? 'Diffusion & Flow · Distributions and Paths' : 'Diffusion & Flow · 분포와 경로';
  try { localStorage.setItem(storageKey, next); } catch { /* The control still works without storage. */ }
  listeners.forEach(listener => listener());
}
document.documentElement.lang = language;
document.title = language === 'en' ? 'Diffusion & Flow · Distributions and Paths' : 'Diffusion & Flow · 분포와 경로';

const decode = text => text.replaceAll('&lt;', '<').replaceAll('&gt;', '>').replaceAll('&amp;', '&');
const translations = new Map(Object.entries(english).map(([ko,en]) => [decode(ko),en]));
const fragments = [...translations].filter(([ko]) => ko.length > 1).sort((a,b) => b[0].length-a[0].length);
const cache = new Map();
export function translate(text) {
  if (language !== 'en' || typeof text !== 'string' || !/[가-힣]/.test(text)) return text;
  if (cache.has(text)) return cache.get(text);
  const trimmed = text.trim();
  let result = translations.get(trimmed);
  if (result === undefined) {
    const pattern = patterns.find(([regex]) => regex.test(trimmed));
    if (pattern) result = trimmed.replace(...pattern);
  }
  if (result !== undefined) result = text.replace(trimmed,result);
  else {
    result = text;
    // Longest phrases first also cover labels assembled with live numeric values.
    for (const [ko,en] of fragments) if (result.includes(ko)) result = result.replaceAll(ko,en);
  }
  if (/[가-힣]/.test(result)) {
    for (const [ko,en] of fragments) if (result.includes(ko)) result = result.replaceAll(ko,en);
  }
  cache.set(text,result);
  return result;
}
export function translateProps(props) {
  if (!props) return props;
  const out = {...props};
  const value = v => typeof v === 'string' ? translate(v) : Array.isArray(v) ? v.map(value) : v;
  for (const key of ['children','title','alt','aria-label','aria-description','placeholder','label']) {
    if (key in out) out[key] = value(out[key]);
  }
  return out;
}
