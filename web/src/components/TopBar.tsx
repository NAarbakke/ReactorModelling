import { useRef } from "react";
import { api } from "../api";
import { download } from "../lib/exportSvg";
import { useTheme, type ThemeChoice } from "../lib/theme";
import { useModel } from "../state";

export function TopBar() {
  const { scenario, setScenario, setValue, validation, run, runState, runError, autoRun, setAutoRun, stale, result } = useModel();
  const { choice, setChoice } = useTheme();
  const file = useRef<HTMLInputElement>(null);
  const name = (scenario?.name as string) ?? "";
  const valid = validation?.ok ?? false;

  const save = async () => {
    if (!scenario) return;
    const text = await api.toToml(scenario);
    download(new Blob([text], { type: "application/toml" }), `${name || "scenario"}.toml`);
  };
  const load = async (f: File) => {
    try {
      setScenario(await api.parseToml(await f.text()));
    } catch (e) {
      alert(`Could not load ${f.name}:\n${(e as Error).message}`);
    }
  };
  const exportResults = async () => {
    if (!scenario) return;
    download(await api.exportZip(scenario), `${name || "scenario"}-result.zip`);
  };

  return (
    <header className="topbar">
      <span className="brand">reactorcore</span>
      <input className="scenario-name" aria-label="Scenario name" value={name}
        onChange={(e) => setValue("name", e.target.value)} />
      <button className="btn small" onClick={() => file.current?.click()}>Open…</button>
      <input ref={file} type="file" accept=".toml" hidden onChange={(e) => { const f = e.target.files?.[0]; if (f) load(f); e.target.value = ""; }} />
      <button className="btn small" onClick={save} disabled={!valid}>Save</button>
      <button className="btn small" onClick={async () => setScenario(await api.reference())}>Reference design</button>
      <span className="spacer" />
      {runState === "error" && <span className="status critical" title={runError ?? ""}>✕ {runError?.slice(0, 60)}</span>}
      {!valid && validation && <span className="status critical" title={validation.error ?? ""}>✕ invalid inputs</span>}
      {runState === "running" && <span className="muted"><span className="spinner" /> solving…</span>}
      {runState !== "running" && stale && valid && <span className="muted">inputs changed</span>}
      <label className="check" title="Solve automatically half a second after each change">
        <input type="checkbox" checked={autoRun} onChange={(e) => setAutoRun(e.target.checked)} /> auto-run
      </label>
      <button className="btn primary" onClick={run} disabled={!valid || runState === "running"}>Run</button>
      <button className="btn small" onClick={exportResults} disabled={!result || stale} title="Result files (npz, csv, summary, scenario) as a zip">
        Export results
      </button>
      <div className="seg" role="group" aria-label="Theme">
        {(["system", "light", "dark"] as ThemeChoice[]).map((t) => (
          <button key={t} aria-pressed={choice === t} onClick={() => setChoice(t)}>{t}</button>
        ))}
      </div>
    </header>
  );
}
