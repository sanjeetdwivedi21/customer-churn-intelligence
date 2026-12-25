import type { Metadata } from "next";
import { AuthGate } from "@/components/AuthGate";
import { Shell } from "@/components/Shell";
import { AuthProvider } from "@/lib/auth";
import { AppProvider } from "@/lib/state";
import "./globals.css";

export const metadata: Metadata = { title: "Customer Churn Intelligence" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <AuthProvider>
          <AuthGate><AppProvider><Shell>{children}</Shell></AppProvider></AuthGate>
        </AuthProvider>
      </body>
    </html>
  );
}
