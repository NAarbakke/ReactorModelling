// Reading and writing scenario values by dotted path ("design.channels.pitch"), immutably.
import type { Scenario } from "../types";

export function getPath(obj: unknown, path: string): unknown {
  let cur: unknown = obj;
  for (const key of path.split(".")) {
    if (cur === null || typeof cur !== "object") return undefined;
    cur = (cur as Record<string, unknown>)[key];
  }
  return cur;
}

/** A copy of `obj` with `path` set to `value`; `undefined` removes the key. Intermediate
 * objects are created as needed. The input is never modified. */
export function setPath<T extends Scenario>(obj: T, path: string, value: unknown): T {
  const [head, ...rest] = path.split(".");
  const copy: Record<string, unknown> = { ...obj };
  if (rest.length === 0) {
    if (value === undefined) delete copy[head];
    else copy[head] = value;
    return copy as T;
  }
  const child = copy[head];
  const base = child !== null && typeof child === "object" ? (child as Scenario) : {};
  copy[head] = setPath(base, rest.join("."), value);
  return copy as T;
}

/** SI value → display value, rounded to remove floating-point noise (0.0045 m × 1000 → 4.5). */
export function toDisplay(si: number, scale: number): number {
  return Number.parseFloat((si * scale).toPrecision(12));
}

export function fromDisplay(display: number, scale: number): number {
  return Number.parseFloat((display / scale).toPrecision(12));
}
