export function DisclaimerBanner() {
  return (
    <div className="disclaimer-banner" role="note">
      <span className="disclaimer-pill">Research Prototype</span>
      <p>
        NeuroMind AI evaluates Motor Imagery EEG classification models (MiniRocket + Ridge
        and CNN-LSTM) on PhysioNet Subject 1 recordings for scientific research only. It is{' '}
        <strong>not a medical device or clinical diagnostic system</strong>.
      </p>
    </div>
  );
}
