import type { ModelWarning } from "../types";

/** The diffusion model's known gaps against OpenMC (warnings with code model_uncertainty). */
export function modelLimits(warnings: ModelWarning[] | undefined): ModelWarning[] {
  return (warnings ?? []).filter((w) => w.code === "model_uncertainty");
}

export function ModelLimits({ warnings }: { warnings: ModelWarning[] | undefined }) {
  const limits = modelLimits(warnings);
  if (!limits.length) return null;
  return (
    <section className="limits" aria-label="Model limits">
      <h3>⚠ Model limits <span className="muted">diffusion against OpenMC, not calibrated</span></h3>
      <ul>
        {limits.map((w) => (
          <li key={w.message}>{w.message.charAt(0).toUpperCase() + w.message.slice(1)}</li>
        ))}
      </ul>
      <div className="muted src">{limits[0].location}</div>
    </section>
  );
}
