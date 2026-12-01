import type { Metadata } from "next";
import { AppRouterCacheProvider } from "@mui/material-nextjs/v16-appRouter";
import "@fontsource-variable/dm-sans";
import "./globals.css";
import { DashboardTheme } from "./theme";

export const metadata: Metadata = {
  title: "Beijing Air · PM2.5 Forecast",
  description: "Next-hour PM2.5 forecasts for Beijing and a 24-hour retrospective comparison with CAMS.",
};

export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <AppRouterCacheProvider options={{ enableCssLayer: true }}>
          <DashboardTheme>{children}</DashboardTheme>
        </AppRouterCacheProvider>
      </body>
    </html>
  );
}
