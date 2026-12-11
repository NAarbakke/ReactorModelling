// The input forms, built from the server's schema (grouped like the scenario data model).
import { useEffect, useState } from "react";
import { fromDisplay, getPath, toDisplay } from "../lib/paths";
import { useModel } from "../state";
import type { FieldSpec, InputGroup, Scenario } from "../types";

const SECTIONS: Record<InputGroup["section"], string> = {
  operation: "Operation",
  design: "Design",
  requirements: "Requirements",
  settings: "Settings",
};

/** Switching the core shape keeps its equivalent area. */
function reshape(scenario: Scenario, kind: string): Record<string, unknown> {
  const shape = getPath(scenario, "design.shape") as Record<string, number> & { kind: string };
  const area =
    shape.kind === "round" ? (Math.PI * shape.D ** 2) / 4
      : shape.kind === "square" ? shape.side ** 2
        : shape.W * shape.H;
  const side = Number(Math.sqrt(area).toPrecision(4));
  if (kind === "round") return { kind, D: Number(Math.sqrt((4 * area) / Math.PI).toPrecision(4)) };
  if (kind === "square") return { kind, side };
  return { kind, W: side, H: side };
}

function NumberField({ spec, value, onChange }: {
  spec: FieldSpec;
  value: number | undefined;
  onChange: (v: number | undefined) => void;
}) {
  const shown = value === undefined || value === null ? "" : String(toDisplay(value, spec.scale));
  const [draft, setDraft] = useState(shown);
  const [editing, setEditing] = useState(false);
  useEffect(() => {
    if (!editing) setDraft(shown);
  }, [shown, editing]);

  const commit = (text: string) => {
    if (text.trim() === "") {
      if (spec.nullable) onChange(undefined);
      return;
    }
    const n = Number(text);
    if (!Number.isFinite(n)) return;
    const si = fromDisplay(n, spec.scale);
    onChange(spec.kind === "integer" ? Math.round(si) : si);
  };

  const hasRange = spec.min !== null && spec.max !== null;
  const display = value === undefined || value === null ? undefined : toDisplay(value, spec.scale);
  return (
    <div className="control">
      {hasRange && (
        <input
          type="range"
          aria-label={spec.label}
          min={spec.min ?? undefined}
          max={spec.max ?? undefined}
          step={spec.step ?? "any"}
          value={display ?? spec.min ?? 0}
          disabled={display === undefined}
          onChange={(e) => commit(e.target.value)}
        />
      )}
      <input
        type="number"
        aria-label={spec.label}
        value={draft}
        step={spec.step ?? "any"}
        placeholder={spec.nullable ? "auto" : undefined}
        onFocus={() => setEditing(true)}
        onChange={(e) => {
          setDraft(e.target.value);
          commit(e.target.value);
        }}
        onBlur={() => {
          setEditing(false);
          setDraft(shown);
        }}
      />
    </div>
  );
}

function Field({ spec, invalid }: { spec: FieldSpec; invalid: boolean }) {
  const { scenario, setValue } = useModel();
  if (!scenario) return null;
  if (spec.when && getPath(scenario, spec.when[0]) !== spec.when[1]) return null;
  const value = getPath(scenario, spec.path);
  const coupled = getPath(scenario, "settings.power_shape") !== "prescribed";

  let control;
  if (spec.kind === "select") {
    control = (
      <select
        aria-label={spec.label}
        value={value === undefined || value === null ? "" : String(value)}
        onChange={(e) => {
          const opt = spec.options?.find((o) => String(o.value ?? "") === e.target.value);
          const v = opt?.value ?? undefined;
          if (spec.path === "design.shape.kind") setValue("design.shape", reshape(scenario, String(v)));
          else setValue(spec.path, v === null ? undefined : v);
        }}
      >
        {spec.options?.map((o) => (
          <option
            key={String(o.value)}
            value={String(o.value ?? "")}
            disabled={o.needs_prescribed && coupled}
          >
            {o.label}
            {o.needs_prescribed ? " (no cross sections: prescribed shape only)" : ""}
          </option>
        ))}
      </select>
    );
  } else if (spec.kind === "boolean") {
    control = (
      <label className="check">
        <input
          type="checkbox"
          checked={Boolean(value)}
          onChange={(e) => setValue(spec.path, e.target.checked)}
        />
        {value ? "on" : "off"}
      </label>
    );
  } else {
    control = (
      <NumberField
        spec={spec}
        value={value as number | undefined}
        onChange={(v) => setValue(spec.path, v)}
      />
    );
  }
  return (
    <div className={`field${invalid ? " invalid" : ""}`}>
      <div className="label">
        <span>{spec.label}</span>
        {spec.unit && <span className="unit">{spec.unit}</span>}
      </div>
      {control}
      {spec.help && <div className="help">{spec.help}</div>}
    </div>
  );
}

function Group({ group }: { group: InputGroup }) {
  const { scenario, setValue, validation } = useModel();
  if (!scenario) return null;
  const present = group.optional === null || getPath(scenario, group.optional) !== undefined;
  const errPath = validation && !validation.ok ? validation.path : null;
  const prefix = group.optional ?? commonPrefix(group.fields.map((f) => f.path));
  const parent = (p: string) => p.split(".").slice(0, -1).join(".");
  const groupInvalid =
    errPath !== null &&
    ((prefix.split(".").length >= 2 && errPath.startsWith(prefix)) ||
      group.fields.some((f) => errPath === f.path || errPath === parent(f.path)));
  return (
    <details className="group" open={group.section !== "settings" && group.id !== "hot_channel_factors"}>
      <summary>
        <span className="chev">▸</span>
        {group.label}
        {groupInvalid && <span className="badge status critical" title={validation?.error ?? ""}>✕ invalid</span>}
        {group.optional !== null && (
          <label className="check badge" onClick={(e) => e.stopPropagation()}>
            <input
              type="checkbox"
              checked={present}
              onChange={(e) =>
                setValue(group.optional!, e.target.checked ? { ...(group.default ?? {}) } : undefined)
              }
            />
            {present ? "included" : "none"}
          </label>
        )}
      </summary>
      {present && (
        <div className="fields">
          {group.fields.map((f) => (
            <Field key={f.path} spec={f} invalid={errPath === f.path} />
          ))}
          {groupInvalid && <div className="help" style={{ color: "var(--critical-text)" }}>{validation?.error}</div>}
        </div>
      )}
    </details>
  );
}

function commonPrefix(paths: string[]): string {
  const parts = paths.map((p) => p.split("."));
  const out: string[] = [];
  for (let i = 0; ; i++) {
    const seg = parts[0]?.[i];
    if (seg === undefined || parts.some((p) => p[i] !== seg || p.length === i + 1)) break;
    out.push(seg);
  }
  return out.join(".");
}

export function InputPanel() {
  const { schema, validation } = useModel();
  if (!schema) return <div className="empty">Loading…</div>;
  let section = "";
  return (
    <>
      {validation && !validation.ok && !validation.path && (
        <div className="banner error" style={{ margin: "8px 12px" }}>{validation.error}</div>
      )}
      {schema.groups.map((g) => {
        const title = g.section !== section ? SECTIONS[g.section] : null;
        section = g.section;
        return (
          <div key={g.id}>
            {title && <div className="section-title">{title}</div>}
            <Group group={g} />
          </div>
        );
      })}
    </>
  );
}
