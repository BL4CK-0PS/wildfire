import { serve } from "bun";
import path from "node:path";
import index from "./index.html";

const API_BASE = (process.env.API_BASE_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");
const PUBLIC_DIR = path.resolve(import.meta.dir, "..", "public");

async function servePublicFile(pathname: string): Promise<Response | null> {
  const safePath = path.normalize(pathname).replace(/^(\.\.(\/|\\|$))+/, "");
  const fullPath = path.join(PUBLIC_DIR, safePath);
  if (!fullPath.startsWith(PUBLIC_DIR)) return null;
  const file = Bun.file(fullPath);
  if (await file.exists()) {
    return new Response(file);
  }
  return null;
}

const server = serve({
  port: Number(process.env.PORT ?? 5173),
  hostname: process.env.HOST ?? "127.0.0.1",
  routes: {
    "/api/*": async (req) => {
      const url = new URL(req.url);
      const target = `${API_BASE}${url.pathname}${url.search}`;
      try {
        const res = await fetch(target, {
          method: req.method,
          headers: req.headers,
          body: req.method === "GET" || req.method === "HEAD" ? undefined : req.body,
        });
        return new Response(res.body, {
          status: res.status,
          statusText: res.statusText,
          headers: res.headers,
        });
      } catch {
        return Response.json(
          { detail: `Backend API unreachable at ${API_BASE}` },
          { status: 502 },
        );
      }
    },
    "/assets/*": async (req) => {
      const url = new URL(req.url);
      return (await servePublicFile(url.pathname)) ?? new Response("Not found", { status: 404 });
    },
    "/data/*": async (req) => {
      const url = new URL(req.url);
      return (await servePublicFile(url.pathname)) ?? new Response("Not found", { status: 404 });
    },
    "/*": index,
  },
  development: process.env.NODE_ENV !== "production" && {
    hmr: true,
    console: true,
  },
});

console.log(`THE FIRELINE React dashboard running at ${server.url} (API proxy -> ${API_BASE})`);
