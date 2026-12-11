// The app's state: the scenario being edited, its validation and geometry (live), and the latest
// result. Inputs are validated and the geometry redrawn ~200 ms after the last edit; solving is
// explicit (Run) or automatic after a pause when auto-run is on. The previous result stays on
// screen, dimmed, until the new one arrives.
import {
  createContext, useCallback, useContext, useEffect, useMemo, useRef, useState,
  type ReactNode,
} from "react";
import { api, ApiError } from "./api";
import { getPath, setPath } from "./lib/paths";
import type { Geometry, Result, Scenario, Schema, Validation } from "./types";

export type RunState = "idle" | "running" | "error";

interface ModelState {
  schema: Schema | null;
  scenario: Scenario | null;
  validation: Validation | null;
  geometry: Geometry | null;
  result: Result | null;
  /** True when the result was computed for different inputs than those now shown. */
  stale: boolean;
  runState: RunState;
  runError: string | null;
  autoRun: boolean;
  setAutoRun: (on: boolean) => void;
  setValue: (path: string, value: unknown) => void;
  setScenario: (s: Scenario) => void;
  run: () => void;
  resultScenario: Scenario | null;
}

const ModelContext = createContext<ModelState | null>(null);
const key = (s: Scenario | null) => (s ? JSON.stringify(s) : "");

export function ModelProvider({ children }: { children: ReactNode }) {
  const [schema, setSchema] = useState<Schema | null>(null);
  const [scenario, setScenarioState] = useState<Scenario | null>(null);
  const [validation, setValidation] = useState<Validation | null>(null);
  const [geometry, setGeometry] = useState<Geometry | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [resultScenario, setResultScenario] = useState<Scenario | null>(null);
  const [runState, setRunState] = useState<RunState>("idle");
  const [runError, setRunError] = useState<string | null>(null);
  const [autoRun, setAutoRun] = useState(() => localStorage.getItem("autoRun") === "1");
  const runAbort = useRef<AbortController | null>(null);

  // initial load: schema + the last scenario of this browser, or the reference design
  useEffect(() => {
    api.schema().then(setSchema);
    const saved = localStorage.getItem("scenario");
    if (saved) setScenarioState(JSON.parse(saved));
    else api.reference().then(setScenarioState);
  }, []);

  useEffect(() => localStorage.setItem("autoRun", autoRun ? "1" : "0"), [autoRun]);

  const run = useCallback(() => {
    if (!scenario) return;
    runAbort.current?.abort();
    const ctrl = new AbortController();
    runAbort.current = ctrl;
    const s = scenario;
    setRunState("running");
    setRunError(null);
    api
      .evaluate(s, ctrl.signal)
      .then((r) => {
        setResult(r);
        setResultScenario(s);
        setRunState("idle");
      })
      .catch((e: unknown) => {
        if (ctrl.signal.aborted) return;
        setRunState("error");
        setRunError(e instanceof ApiError || e instanceof Error ? e.message : String(e));
      });
  }, [scenario]);

  // live validation and geometry, then auto-run
  useEffect(() => {
    if (!scenario) return;
    localStorage.setItem("scenario", JSON.stringify(scenario));
    const ctrl = new AbortController();
    const timer = setTimeout(async () => {
      try {
        const v = await api.validate(scenario, ctrl.signal);
        setValidation(v);
        if (!v.ok) return;
        setGeometry(await api.geometry(scenario, ctrl.signal));
      } catch {
        /* aborted or server restarting: the next edit retries */
      }
    }, 200);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [scenario]);

  useEffect(() => {
    if (!autoRun || !scenario || !validation?.ok) return;
    if (key(scenario) === key(resultScenario)) return;
    const timer = setTimeout(run, 500);
    return () => clearTimeout(timer);
  }, [autoRun, scenario, validation, run, resultScenario]);

  const setValue = useCallback((path: string, value: unknown) => {
    setScenarioState((s) => (s ? setPath(s, path, value) : s));
  }, []);

  const value = useMemo<ModelState>(
    () => ({
      schema,
      scenario,
      validation,
      geometry,
      result,
      stale: result !== null && key(scenario) !== key(resultScenario),
      runState,
      runError,
      autoRun,
      setAutoRun,
      setValue,
      setScenario: setScenarioState,
      run,
      resultScenario,
    }),
    [schema, scenario, validation, geometry, result, resultScenario, runState, runError, autoRun,
      setValue, run],
  );
  return <ModelContext.Provider value={value}>{children}</ModelContext.Provider>;
}

export function useModel(): ModelState {
  const m = useContext(ModelContext);
  if (!m) throw new Error("useModel outside ModelProvider");
  return m;
}

export { getPath };
