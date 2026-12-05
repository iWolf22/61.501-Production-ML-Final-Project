import Link from "next/link";
import { RefreshButton } from "./refresh-button";

const TABS = [{ href: "/", label: "Forecast" }, { href: "/training", label: "Training & evaluation" }] as const;

export function SiteHeader({ current }: { current: (typeof TABS)[number]["href"] }) {
  return (
    <header className="site-header">
      <div className="shell flex items-center justify-between gap-4">
        <span className="wordmark"><i aria-hidden="true"><b /><b /><b /></i>Beijing Air</span>
        <RefreshButton />
      </div>
      <nav className="shell tabs" aria-label="Dashboard sections">
        {TABS.map(({ href, label }) => (
          <Link key={href} href={href} aria-current={href === current ? "page" : undefined}>{label}</Link>
        ))}
      </nav>
    </header>
  );
}
