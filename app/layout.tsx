import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "FootballIQ — Pitch-Vision Tactical Intelligence Platform",
  description:
    "AI-Powered Football Event Detection, Passing Networks, Experimental Offside Geometry & Evaluation Platform (DEPI Graduation Project).",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen antialiased selection:bg-emerald-500/30 selection:text-emerald-200">
        {children}
      </body>
    </html>
  );
}
