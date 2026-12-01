"use client";

import { createTheme, ThemeProvider } from "@mui/material/styles";

const theme = createTheme({
  palette: { primary: { main: "#08675a" }, text: { primary: "#172d29", secondary: "#4c635e" } },
  typography: { fontFamily: '"DM Sans Variable", system-ui, sans-serif' },
  shape: { borderRadius: 10 },
  components: {
    MuiButtonBase: { defaultProps: { disableRipple: true } },
  },
});

export function DashboardTheme({ children }: { children: React.ReactNode }) {
  return <ThemeProvider theme={theme}>{children}</ThemeProvider>;
}
