import type { PillVariant } from "../types/fireline";

interface TopBarProps {
  apiPill: { text: string; variant: PillVariant };
  modePill: { text: string; variant: PillVariant };
  simPill: { text: string; variant: PillVariant };
  satPill: { text: string; variant: PillVariant };
  wxPill: { text: string; variant: PillVariant };
}

export function TopBar({ apiPill, modePill, simPill, satPill, wxPill }: TopBarProps) {
  return (
    <header className="topbar">
      <div className="brand">
        <div className="brand-mark" aria-hidden="true">
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
            <path
              d="M12 2C13.5 6 10.5 7.2 10.5 10.2C10.5 12.1 11.8 13.1 11.8 15.2C11.8 18.2 9.8 19.2 9.8 22C13.2 21.6 16 19.5 16 15.8C16 13.1 14.7 11.6 13.8 9.7C13.1 8.2 13.1 6.2 13.8 4.6C12.6 4.8 11.2 3.8 12 2Z"
              fill="#F2B06A"
            />
            <path
              d="M12 21.5C9.6 21.5 7.5 19.8 7.5 17.2C7.5 15.2 8.7 14.1 9.8 12.8C9.8 14.4 10.8 15.2 11.8 16.1C11.6 14.9 12.1 13.8 13 12.8C13.3 14.4 14.8 15.2 14.8 17.1C14.8 19.8 13.2 21.5 12 21.5Z"
              fill="#E07A4A"
            />
          </svg>
        </div>
        <div>
          <p className="eyebrow">OOTY HACKS 2026 / MISSION 01</p>
          <h1>THE FIRELINE</h1>
          <p className="subtitle">Wildfire simulation &amp; containment operations dashboard</p>
        </div>
      </div>

      <div className="topbar-right">
        <div className="status-cluster">
          <span className={`pill pill-${apiPill.variant}`} title="Backend API status">
            {apiPill.text}
          </span>
          <span className={`pill pill-${modePill.variant}`} title="Current data mode">
            {modePill.text}
          </span>
          <span className={`pill pill-${simPill.variant}`} title="Simulation/playback status">
            {simPill.text}
          </span>
          <span className={`pill pill-${satPill.variant}`} title="NASA FIRMS satellite feed status">
            {satPill.text}
          </span>
          <span className={`pill pill-${wxPill.variant}`} title="Open-Meteo weather feed status">
            {wxPill.text}
          </span>
        </div>
        <div className="meta-cluster">
          <div>
            <span>Grid</span>
            <strong>64×64</strong> <span className="muted-inline">(100 m/cell)</span>
          </div>
          <div>
            <span>Tick</span>
            <strong>10 min</strong> <span className="muted-inline">external step</span>
          </div>
        </div>
      </div>
    </header>
  );
}
