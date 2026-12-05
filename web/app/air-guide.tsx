import { UNIT, value } from "./forecast";

// PM2.5 bands of China's HJ 633-2012 air quality index. The standard defines them for 24-hour averages.
const BANDS = [
  { upTo: 35, name: "Excellent", color: "#2e8b57", icon: "✓", range: "0–35",
    outdoor: "Good time for running, cycling and other outdoor exercise.",
    sensitive: "No restrictions.", home: "Open windows and air out rooms." },
  { upTo: 75, name: "Good", color: "#c99700", icon: "✓", range: "35–75",
    outdoor: "Normal outdoor activity is fine.",
    sensitive: "Unusually sensitive people should ease off long, hard exercise outside.", home: "Airing rooms is fine." },
  { upTo: 115, name: "Lightly polluted", color: "#e0701b", icon: "!", range: "75–115",
    outdoor: "Shorten long or strenuous outdoor exercise.",
    sensitive: "Children, older people and those with heart or lung disease should cut back outside.",
    home: "Keep airing short." },
  { upTo: 150, name: "Moderately polluted", color: "#cc3d3d", icon: "!", range: "115–150",
    outdoor: "Move hard exercise indoors and limit time outside.",
    sensitive: "Avoid long or strenuous outdoor activity.",
    home: "Close windows; run an air purifier if you have one." },
  { upTo: 250, name: "Heavily polluted", color: "#8e3a80", icon: "!!", range: "150–250",
    outdoor: "Avoid outdoor exercise. Wear a well-fitting N95 or KN95 mask outside.",
    sensitive: "Stay indoors.", home: "Keep windows closed and run an air purifier." },
  { upTo: Infinity, name: "Severely polluted", color: "#6e1f2f", icon: "!!", range: "250+",
    outdoor: "Stay indoors. If you must go out, keep it short and wear an N95 or KN95 mask.",
    sensitive: "Stay indoors and avoid exertion.", home: "Keep windows closed and run an air purifier." },
] as const;

export const band = (pm25: number) => BANDS.find(({ upTo }) => pm25 <= upTo) ?? BANDS[BANDS.length - 1];

export function BandLabel({ pm25 }: { pm25: number }) {
  const { name, color, icon } = band(pm25);
  return <span className="band-label"><i aria-hidden="true" style={{ background: color }}>{icon}</i>{name}</span>;
}

export function AirGuide({ pm25, source }: { pm25: number; source: string }) {
  const current = band(pm25);
  return (
    <section className="history-card" aria-labelledby="air-guide">
      <div className="history-heading">
        <h2 id="air-guide">What to do next hour</h2>
        <p>Based on the {source} forecast of {value(pm25)} {UNIT}.</p>
      </div>
      <ol className="band-scale">
        {BANDS.map((item) => (
          <li key={item.name} aria-current={item === current ? "true" : undefined} style={{ borderColor: item.color }}>
            <strong>{item.name}</strong><span>{item.range}</span>
            {item === current && <em>▲ Forecast</em>}
          </li>
        ))}
      </ol>
      <div className="metric-grid grid gap-3 sm:grid-cols-3">
        <div><strong>Outdoor activity</strong><span>{current.outdoor}</span></div>
        <div><strong>Sensitive groups</strong><span>{current.sensitive}</span></div>
        <div><strong>At home</strong><span>{current.home}</span></div>
      </div>
      <p className="guide-note">
        Ranges follow China&apos;s HJ 633-2012 PM2.5 bands, which are defined for 24-hour averages, so treat an hourly
        reading as a guide. This is general information, not medical advice.
      </p>
    </section>
  );
}
