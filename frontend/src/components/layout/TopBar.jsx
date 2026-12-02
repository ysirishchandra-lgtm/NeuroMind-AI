import { NAV_SECTIONS } from './SidebarNav';

function findSectionTitle(activeSection) {
  for (const group of NAV_SECTIONS) {
    const match = group.items.find((item) => item.id === activeSection);
    if (match) {
      return { group: group.group, label: match.label };
    }
  }
  return { group: 'Workspace', label: 'NeuroMind AI' };
}

export function TopBar({
  activeSection,
  onSelectSection,
  backendPillStatus,
  backendPillText,
  isLoading,
  onRefresh,
  onOpenMobileNav,
}) {
  const current = findSectionTitle(activeSection);
  const allItems = NAV_SECTIONS.flatMap((g) => g.items);

  return (
    <header className="topbar">
      <div className="topbar-main">
        <div className="topbar-left">
          <button
            type="button"
            className="mobile-menu-btn"
            onClick={onOpenMobileNav}
            aria-label="Open navigation menu"
          >
            <svg viewBox="0 0 20 20" fill="none" width="18" height="18" aria-hidden="true">
              <path d="M3 5h14M3 10h14M3 15h14" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
            </svg>
          </button>
          <div>
            <div className="topbar-breadcrumb">
              <span>NeuroMind AI</span>
              <span aria-hidden="true">/</span>
              <span>{current.group}</span>
            </div>
            <h1 className="topbar-title">{current.label}</h1>
          </div>
        </div>

        <div className="topbar-right">
          <span className="research-badge">Research Prototype · Non-Clinical</span>
          <span className={`status-pill ${backendPillStatus}`} aria-live="polite">
            <span className="status-dot" aria-hidden="true" />
            {backendPillText}
          </span>
          <button
            type="button"
            className="refresh-btn"
            onClick={onRefresh}
            disabled={isLoading}
          >
            {isLoading ? 'Syncing...' : 'Refresh Status'}
          </button>
        </div>
      </div>

      <div className="mobile-section-strip" role="tablist" aria-label="Quick section navigation">
        {allItems.map((item) => (
          <button
            key={item.id}
            type="button"
            role="tab"
            aria-selected={activeSection === item.id}
            className={`strip-pill ${activeSection === item.id ? 'active' : ''}`}
            onClick={() => onSelectSection(item.id)}
          >
            {item.shortLabel}
          </button>
        ))}
      </div>
    </header>
  );
}
