// Localize JSX text and accessible labels without replacing DOM nodes or remounting experiments.
import { createElement } from 'react';
import { jsx as reactJsx, jsxs as reactJsxs, Fragment } from 'react/jsx-runtime';
import { jsxDEV as reactJsxDEV } from 'react/jsx-dev-runtime';
import { translateProps, useLanguage } from './locale.js';
const wrappers = new WeakMap();
function localized(type) {
  if (typeof type !== 'function') return type;
  if (!wrappers.has(type)) {
    function LocalizedComponent(props) {
      useLanguage();
      return createElement(type, translateProps(props));
    }
    LocalizedComponent.displayName = `Localized(${type.displayName || type.name || 'Component'})`;
    wrappers.set(type,LocalizedComponent);
  }
  return wrappers.get(type);
}
export { Fragment };
export const jsx = (type, props, key) => reactJsx(localized(type), translateProps(props), key);
export const jsxs = (type, props, key) => reactJsxs(localized(type), translateProps(props), key);
export const jsxDEV = (type, props, key, ...rest) => reactJsxDEV(localized(type), translateProps(props), key, ...rest);
