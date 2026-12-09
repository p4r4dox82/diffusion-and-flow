import { setLanguage, useLanguage } from '../i18n/locale.js';

export default function LanguageToggle() {
  const language = useLanguage();
  return <div className="language-toggle" role="group" aria-label={language === 'en' ? 'Page language' : '페이지 언어'}>
    <button type="button" lang="ko" aria-pressed={language === 'ko'} onClick={() => setLanguage('ko')}>Korean</button>
    <button type="button" lang="en" aria-pressed={language === 'en'} onClick={() => setLanguage('en')}>English</button>
  </div>;
}
