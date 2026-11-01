import "./globals.css";
export const metadata = { title: "TBR Playground" };
export default function RootLayout({ children }: { children: React.ReactNode }) {
  return <html lang="th"><body>{children}</body></html>;
}
