// Macrobond Web API series provider for the Term Premium Atlas.
// Spec: https://help.macrobond.com/apis-feeds-connectors/web-api-series-provider/
// Macrobond config Host: https://<project>.supabase.co/functions/v1/macrobond
// Auth: HTTP Basic against the MB_USER / MB_PASSWORD function secrets.
// Data logic lives in the private `macrobond` schema (see supabase/migrations).
import postgres from "npm:postgres@3.4.5";

const sql = postgres(Deno.env.get("SUPABASE_DB_URL")!, { max: 3, prepare: false });
const USER = Deno.env.get("MB_USER") ?? "";
const PASS = Deno.env.get("MB_PASSWORD") ?? "";

const HEADERS = {
  "Content-Type": "application/json; charset=utf-8",
  "Cache-Control": "no-cache, private",
};
const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: HEADERS });

function safeEqual(a: string, b: string): boolean {
  const x = new TextEncoder().encode(a), y = new TextEncoder().encode(b);
  let diff = x.length ^ y.length;
  for (let i = 0; i < Math.max(x.length, y.length); i++) diff |= (x[i] ?? 0) ^ (y[i] ?? 0);
  return diff === 0;
}

function authorised(req: Request): boolean {
  if (!USER || !PASS) return false; // fail closed until secrets are set
  const h = req.headers.get("authorization") ?? "";
  if (!h.toLowerCase().startsWith("basic ")) return false;
  let decoded = "";
  try { decoded = atob(h.slice(6).trim()); } catch { return false; }
  const i = decoded.indexOf(":");
  if (i < 0) return false;
  return safeEqual(decoded.slice(0, i), USER) && safeEqual(decoded.slice(i + 1), PASS);
}

async function one(q: Promise<{ r: unknown }[]>) {
  return (await q)[0].r;
}

Deno.serve(async (req) => {
  if (!authorised(req)) {
    return new Response("Unauthorized", {
      status: 401,
      headers: { ...HEADERS, "WWW-Authenticate": 'Basic realm="term-premium-atlas"' },
    });
  }
  const url = new URL(req.url);
  const method = url.pathname.split("/").filter(Boolean).pop()?.toLowerCase() ?? "";
  const p = url.searchParams;
  try {
    switch (method) {
      case "getcapabilities":
        return json({ browse: true, search: true, meta: true, allowMultipleSeriesPerRequest: true });
      case "loadseries":
      case "loadmeta": {
        const names = p.getAll("n");
        const metaOnly = method === "loadmeta";
        const out = [];
        for (const n of names) {
          out.push(await one(sql`select macrobond.load_series(${n}, ${metaOnly}) as r`));
        }
        return json(out);
      }
      case "searchseries":
        return json(await one(sql`select macrobond.search(${p.get("query") ?? ""}) as r`));
      case "loadtree": {
        // Whole tree is returned at the root; no deferred sub-trees.
        return json(await one(sql`select macrobond.tree() as r`));
      }
      case "listseries": {
        const ref = p.get("reference") ?? p.get("name") ?? p.get("query") ?? "";
        return json(await one(sql`select macrobond.list(${ref}) as r`));
      }
      default:
        return json({ error: `Unknown method '${method}'` }, 404);
    }
  } catch (e) {
    console.error(e);
    return json({ error: "Server error" }, 500);
  }
});
