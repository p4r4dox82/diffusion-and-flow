import MathFormula from './Math.jsx';
import { equations as eq } from '../data/diffusionMath.js';

export function Formula({ name, label }) {
  return <MathFormula tex={eq[name]} block label={label} />;
}

export function Topic({ id, number, title, children, chapter = '00' }) {
  return <section id={id} className="theory-topic" aria-labelledby={`${id}-title`}>
    <p className="topic-number">{chapter}.{number}</p><h3 id={`${id}-title`}>{title}</h3>{children}
  </section>;
}

