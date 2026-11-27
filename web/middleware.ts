import { NextRequest, NextResponse } from "next/server";

// Server-side only: adds X-API-Key to proxied /api/* calls so the key never reaches the browser.
// Active only when both API_URL and API_KEY are set; otherwise next.config.mjs rewrites apply.
export const config = { matcher: "/api/:path*" };

export function middleware(req: NextRequest) {
  const api = process.env.API_URL;
  const key = process.env.API_KEY;
  if (!api || !key) return NextResponse.next();
  const headers = new Headers(req.headers);
  headers.set("x-api-key", key);
  return NextResponse.rewrite(new URL(req.nextUrl.pathname + req.nextUrl.search, api), { request: { headers } });
}
