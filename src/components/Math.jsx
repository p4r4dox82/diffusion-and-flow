import { useMemo } from 'react';
import katex from 'katex';
import 'katex/dist/katex.min.css';

export default function Math({ tex, block = false, label }) {
  const markup = useMemo(() => katex.renderToString(tex, {
    displayMode: block,
    output: 'htmlAndMathml',
    throwOnError: false,
    trust: false,
  }), [tex, block]);
  if (!block) return <span className="math-inline" dangerouslySetInnerHTML={{ __html: markup }} />;
  return <figure className="math-figure">
    <div className="math-scroll" tabIndex={0} role="group" aria-label={label || '수식'} dangerouslySetInnerHTML={{ __html: markup }} />
    {label && <figcaption>{label}</figcaption>}
  </figure>;
}
