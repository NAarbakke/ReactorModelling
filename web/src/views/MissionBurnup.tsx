import { LineChart } from "../charts/LineChart";
import { Panel } from "../components/Panel";
import { usePalette } from "../lib/colors";
import { fmt } from "../lib/format";
import type { Burnup } from "../types";

const LABELS: Record<string, string> = {
  "uranium-235": "U-235 burned",
  "U-238 to Pu-239": "U-239, Np-239, Pu-239 bred",
  xenon: "I-135 / Xe-135",
  samarium: "Nd / Pm / Sm-149",
};
const SHOWN = ["Xe135", "I135", "Sm149", "Pm149", "Np239", "Pu239"];
const NAME: Record<string, string> = {
  Xe135: "Xe-135", I135: "I-135", Sm149: "Sm-149", Pm149: "Pm-149", Np239: "Np-239", Pu239: "Pu-239",
};

/** Reactivity over the mission at constant power, and what it comes from. */
export function MissionBurnup({ burnup }: { burnup: Burnup }) {
  const pal = usePalette();
  const hours = burnup.times_s.map((t) => t / 3600);
  const parts = Object.entries(burnup.breakdown_pcm);
  const scale = Math.max(1e-9, ...parts.map(([, v]) => Math.abs(v)));
  return (
    <Panel title="Mission burnup"
      sub={`${fmt(burnup.duration_s / 3600, 3)} h at ${fmt(burnup.power_W / 1e6, 3)} MW · drums at the critical angle, hot`}
      exportName="mission-burnup">
      <div className="grid-2" style={{ gridTemplateColumns: "minmax(0, 3fr) minmax(260px, 2fr)" }}>
        <LineChart height={260}
          series={[{ id: "drho", label: "Δρ", color: pal.series1, points: hours.map((h, i) => [h, burnup.delta_rho_pcm[i]]), emphasis: true }]}
          xLabel="Time at power [h]" yLabel="Δρ [pcm]" xDomain={[0, hours[hours.length - 1] || 1]}
          refLines={[{ y: -burnup.allowance_pcm, label: `allowance ${fmt(burnup.allowance_pcm, 3)} pcm`, color: pal.textSecondary }]}
        />
        <div>
          <table className="data bars">
            <caption className="muted">Δρ at the end, each group alone [pcm]</caption>
            <tbody>
              {parts.map(([k, v]) => (
                <tr key={k}>
                  <td>{LABELS[k] ?? k}</td>
                  <td style={{ width: "40%" }}>
                    <div className="zero-bar">
                      <span style={{
                        left: v < 0 ? `${50 - (50 * Math.abs(v)) / scale}%` : "50%",
                        width: `${(50 * Math.abs(v)) / scale}%`, background: pal.series1,
                      }} />
                    </div>
                  </td>
                  <td className="num">{v > 0 ? "+" : ""}{fmt(v, 3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <table className="data" style={{ marginTop: 10 }}>
            <caption className="muted">Core inventory at the end</caption>
            <tbody>
              <tr><td>U-235 consumed</td><td className="num">{fmt(burnup.u235_consumed_kg * 1e3, 3)} g</td></tr>
              {SHOWN.filter((n) => n in burnup.inventory_kg).map((n) => (
                <tr key={n}><td>{NAME[n]}</td><td className="num">{fmt(burnup.inventory_kg[n] * 1e3, 3)} g</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <p className="muted" style={{ marginTop: 6 }}>
        Short chain from ENDF/B-VIII.0 at constant flux; fission products outside the chain are left out. The allowance
        (largest loss) raises the excess-reactivity limit.
      </p>
    </Panel>
  );
}
