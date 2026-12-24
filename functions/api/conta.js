// recebe os eventos do site. não guarda ip, nome nem nada que identifique a pessoa.
const TIPOS = ["visita", "peca", "comprar", "compartilhar", "whatsapp"];
export const criar = (db) => db.batch([
  db.prepare("CREATE TABLE IF NOT EXISTS ev (t INTEGER NOT NULL, dia TEXT NOT NULL, tipo TEXT NOT NULL, peca TEXT NOT NULL, s TEXT NOT NULL, origem TEXT NOT NULL, cel INTEGER NOT NULL)"),
  db.prepare("CREATE UNIQUE INDEX IF NOT EXISTS ev_u ON ev (dia, s, tipo, peca)"),
  db.prepare("CREATE INDEX IF NOT EXISTS ev_t ON ev (t)"),
  db.prepare("CREATE TABLE IF NOT EXISTS erro (t INTEGER NOT NULL)")
]);
export const dia = (t) => new Date(t - 3 * 3600e3).toISOString().slice(0, 10); // horário de Brasília
const origem = (h) => !h ? "direto" : /instagram/.test(h) ? "instagram" : /whatsapp|wa\.me/.test(h) ? "whatsapp" : /google|bing|duckduckgo/.test(h) ? "busca" : /tiktok/.test(h) ? "tiktok" : /facebook|fb\./.test(h) ? "facebook" : "outro site";
export async function onRequestPost({ request, env }) {
  const fim = new Response(null, { status: 204 });
  try {
    if (!env.DB) return fim;
    const o = request.headers.get("Origin");
    if (o && new URL(o).host !== new URL(request.url).host) return fim;
    if (/bot|crawl|spider|preview|facebookexternalhit|whatsapp/i.test(request.headers.get("User-Agent") || "")) return fim;
    const x = await request.text();
    if (x.length > 500) return fim;
    const e = JSON.parse(x), peca = String(e.peca || ""), s = String(e.s || "");
    if (!TIPOS.includes(e.tipo) || !/^[a-z0-9-]{0,80}$/.test(peca) || !/^[a-z0-9]{4,12}$/.test(s)) return fim;
    const t = Date.now(), grava = () => env.DB.prepare("INSERT OR IGNORE INTO ev SELECT ?1,?2,?3,?4,?5,?6,?7 WHERE (SELECT COUNT(*) FROM ev WHERE dia=?2 AND s=?5) < 80")
      .bind(t, dia(t), e.tipo, peca, s, origem(String(e.o || "").toLowerCase()), e.cel ? 1 : 0).run();
    try { await grava(); } catch (_) { await criar(env.DB); await grava(); }
  } catch (_) {}
  return fim;
}
