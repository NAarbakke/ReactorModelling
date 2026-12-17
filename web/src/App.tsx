import { useState } from "react";
import { InputPanel } from "./components/InputPanel";
import { TopBar } from "./components/TopBar";
import { DesignMap } from "./views/DesignMap";
import { Details } from "./views/Details";
import { Drums } from "./views/Drums";
import { Flood } from "./views/Flood";
import { Flux } from "./views/Flux";
import { Overview } from "./views/Overview";
import { Profiles } from "./views/Profiles";

const TABS = {
  overview: { label: "Overview", view: Overview },
  profiles: { label: "Axial profiles", view: Profiles },
  flux: { label: "Neutron flux", view: Flux },
  drums: { label: "Reactivity", view: Drums },
  flood: { label: "Water ingress", view: Flood },
  map: { label: "Design-space map", view: DesignMap },
  details: { label: "Details & warnings", view: Details },
} as const;
type Tab = keyof typeof TABS;

export function App() {
  const [tab, setTab] = useState<Tab>(() => (localStorage.getItem("tab") as Tab | null) ?? "overview");
  const View = (TABS[tab] ?? TABS.overview).view;
  return (
    <div className="app">
      <TopBar />
      <div className="main">
        <aside className="sidebar" aria-label="Inputs"><InputPanel /></aside>
        <main className="content">
          <nav className="tabs" role="tablist">
            {(Object.keys(TABS) as Tab[]).map((t) => (
              <button key={t} role="tab" aria-selected={tab === t}
                onClick={() => { setTab(t); localStorage.setItem("tab", t); }}>
                {TABS[t].label}
              </button>
            ))}
          </nav>
          <View />
        </main>
      </div>
    </div>
  );
}
