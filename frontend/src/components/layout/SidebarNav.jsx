export const NAV_SECTIONS = [
  {
    group: 'Overview & Data',
    items: [
      { id: 'overview', label: 'Executive Overview', shortLabel: 'Overview' },
      { id: 'dataset', label: 'EEG Dataset Explorer', shortLabel: 'Dataset' },
      { id: 'preprocessing', label: 'EEG Signal Preprocessing', shortLabel: 'Preprocessing' },
    ],
  },
  {
    group: 'Model Laboratory',
    items: [
      { id: 'lab', label: 'AI Model Laboratory', shortLabel: 'Model Lab' },
      { id: 'model-a', label: 'Model A · MiniRocket + Ridge', shortLabel: 'Model A' },
      { id: 'model-b', label: 'Model B · CNN-LSTM', shortLabel: 'Model B' },
    ],
  },
  {
    group: 'Analytics & Inference',
    items: [
      { id: 'comparison', label: 'Performance Comparison', shortLabel: 'Comparison' },
      { id: 'prediction', label: 'EEG Prediction Workspace', shortLabel: 'Prediction' },
      { id: 'custom-upload', label: 'Custom EEG Upload', shortLabel: 'Upload EDF' },
    ],
  },
];

function NavIcon({ id }) {
  switch (id) {
    case 'overview':
      return (
        <svg viewBox="0 0 20 20" fill="none" className="nav-icon" aria-hidden="true">
          <rect x="2.5" y="2.5" width="6" height="6" rx="1.5" stroke="currentColor" strokeWidth="1.5" />
          <rect x="11.5" y="2.5" width="6" height="6" rx="1.5" stroke="currentColor" strokeWidth="1.5" />
          <rect x="2.5" y="11.5" width="6" height="6" rx="1.5" stroke="currentColor" strokeWidth="1.5" />
          <rect x="11.5" y="11.5" width="6" height="6" rx="1.5" stroke="currentColor" strokeWidth="1.5" />
        </svg>
      );
    case 'dataset':
      return (
        <svg viewBox="0 0 20 20" fill="none" className="nav-icon" aria-hidden="true">
          <path d="M2 10h2.5l1.8-4.5 2.4 9 2.3-7 1.8 2.5H18" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case 'preprocessing':
      return (
        <svg viewBox="0 0 20 20" fill="none" className="nav-icon" aria-hidden="true">
          <path d="M3 5h14M6 10h8M8 15h4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
        </svg>
      );
    case 'lab':
      return (
        <svg viewBox="0 0 20 20" fill="none" className="nav-icon" aria-hidden="true">
          <path d="M7.5 3v4.5L3.8 14.2A2 2 0 0 0 5.5 17h9a2 2 0 0 0 1.7-2.8L12.5 7.5V3M6.5 3h7" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case 'model-a':
    case 'model-b':
      return (
        <svg viewBox="0 0 20 20" fill="none" className="nav-icon" aria-hidden="true">
          <circle cx="5" cy="10" r="2" stroke="currentColor" strokeWidth="1.5" />
          <circle cx="15" cy="5.5" r="2" stroke="currentColor" strokeWidth="1.5" />
          <circle cx="15" cy="14.5" r="2" stroke="currentColor" strokeWidth="1.5" />
          <path d="M7 9.2 13 6.3M7 10.8l6 2.9" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
        </svg>
      );
    case 'comparison':
      return (
        <svg viewBox="0 0 20 20" fill="none" className="nav-icon" aria-hidden="true">
          <path d="M4 16V9M10 16V4M16 16v-6" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
        </svg>
      );
    case 'custom-upload':
      return (
        <svg viewBox="0 0 20 20" fill="none" className="nav-icon" aria-hidden="true">
          <path d="M10 13V4m0 0-3.5 3.5M10 4l3.5 3.5M4 13.5v2A1.5 1.5 0 0 0 5.5 17h9a1.5 1.5 0 0 0 1.5-1.5v-2" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    default:
      return (
        <svg viewBox="0 0 20 20" fill="none" className="nav-icon" aria-hidden="true">
          <path d="M10 2.5 17 6.5v7l-7 4-7-4v-7l7-4Z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
          <circle cx="10" cy="10" r="2.2" fill="currentColor" />
        </svg>
      );
  }
}

export function SidebarNav({
  activeSection,
  onSelectSection,
  modelsAvailable = [],
  mobileOpen,
  onCloseMobile,
}) {
  const hasModelA = modelsAvailable.includes('model_a');
  const hasModelB = modelsAvailable.includes('model_b');

  const handleSelect = (id) => {
    onSelectSection(id);
    if (onCloseMobile) {
      onCloseMobile();
    }
  };

  return (
    <>
      {mobileOpen && (
        <div
          className="sidebar-backdrop"
          onClick={onCloseMobile}
          aria-hidden="true"
        />
      )}
      <aside
        className={`sidebar ${mobileOpen ? 'open' : ''}`}
        aria-label="Primary navigation"
      >
        <div className="sidebar-brand">
          <div className="brand-logo" aria-hidden="true">
            <svg viewBox="0 0 28 28" fill="none">
              <rect x="1" y="1" width="26" height="26" rx="7" stroke="url(#nmGrad)" strokeWidth="1.5" />
              <path
                d="M5 14h3.2l2.1-5.5 2.7 11 2.6-8.2 2 2.7H23"
                stroke="#22d3ee"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <defs>
                <linearGradient id="nmGrad" x1="0" y1="0" x2="28" y2="28">
                  <stop stopColor="#22d3ee" />
                  <stop offset="1" stopColor="#a78bfa" />
                </linearGradient>
              </defs>
            </svg>
          </div>
          <div>
            <div className="brand-title">NeuroMind AI</div>
            <div className="brand-sub">EEG Analytics Studio</div>
          </div>
        </div>

        <nav className="sidebar-nav">
          {NAV_SECTIONS.map((group) => (
            <div className="nav-group" key={group.group}>
              <div className="nav-group-label">{group.group}</div>
              <ul className="nav-list">
                {group.items.map((item) => {
                  const isActive = activeSection === item.id;
                  const isReady =
                    (item.id === 'model-a' && hasModelA) ||
                    (item.id === 'model-b' && hasModelB) ||
                    (item.id === 'comparison' && hasModelA && hasModelB);

                  return (
                    <li key={item.id}>
                      <button
                        type="button"
                        className={`nav-item ${isActive ? 'active' : ''}`}
                        onClick={() => handleSelect(item.id)}
                        aria-current={isActive ? 'page' : undefined}
                      >
                        <NavIcon id={item.id} />
                        <span className="nav-item-text">{item.label}</span>
                        {isReady && <span className="nav-ready-dot" title="Trained & Ready" />}
                      </button>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div className="prototype-chip">Research Prototype</div>
          <p className="sidebar-footnote">
            PhysioNet EEGBCI · Subject 1 · Not for clinical diagnosis.
          </p>
        </div>
      </aside>
    </>
  );
}
