import { useState, type KeyboardEvent, type ReactNode } from "react";
import { nextTabIndex } from "../lib/tabs";

export interface TabDef {
  id: string;
  label: string;
  content: ReactNode;
}

/** Accessible tab set. Panels stay mounted so results survive switching tabs. */
export function Tabs({ tabs, label }: { tabs: TabDef[]; label: string }) {
  const [active, setActive] = useState(0);

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const next = nextTabIndex(e.key, active, tabs.length);
    if (next === null) return;
    e.preventDefault();
    setActive(next);
    document.getElementById(`tab-${tabs[next]!.id}`)?.focus();
  };

  return (
    <>
      <div className="tablist" role="tablist" aria-label={label} onKeyDown={onKeyDown}>
        {tabs.map((t, i) => (
          <button
            key={t.id}
            id={`tab-${t.id}`}
            type="button"
            role="tab"
            className="tab"
            aria-selected={i === active}
            aria-controls={`panel-${t.id}`}
            tabIndex={i === active ? 0 : -1}
            onClick={() => setActive(i)}
          >
            {t.label}
          </button>
        ))}
      </div>
      {tabs.map((t, i) => (
        <div
          key={t.id}
          id={`panel-${t.id}`}
          className="tab-panel"
          role="tabpanel"
          aria-labelledby={`tab-${t.id}`}
          hidden={i !== active}
        >
          {t.content}
        </div>
      ))}
    </>
  );
}
