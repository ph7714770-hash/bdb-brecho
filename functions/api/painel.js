import { criar, dia } from "./conta.js";
const cab = { "Cache-Control": "no-store", "X-Robots-Tag": "noindex", "X-Content-Type-Options": "nosniff" };
const json = (d, status = 200, h = {}) => Response.json(d, { status, headers: { ...cab, ...h } });
const enc = new TextEncoder();
const assina = async (senha, msg) => {
  const k = await crypto.subtle.importKey("raw", enc.encode(senha), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  return [...new Uint8Array(await crypto.subtle.sign("HMAC", k, enc.encode(msg)))].map((b) => b.toString(16).padStart(2, "0")).join("");
};
const igual = (a, b) => { let d = a.length ^ b.length; for (let i = 0; i < a.length; i++) d |= a.charCodeAt(i) ^ b.charCodeAt(i % (b.length || 1)); return d === 0; };
const falta = (env) => !env.DB ? "banco" : !env.PAINEL_SENHA || env.PAINEL_SENHA.length < 8 ? "senha" : "";
const biscoito = (v, s) => `bdb_painel=${v}; Path=/api/painel; Max-Age=${s}; HttpOnly; Secure; SameSite=Strict`;

export async function onRequestPost({ request, env }) {   // entrar
  const f = falta(env); if (f) return json({ falta: f }, 503);
  const o = request.headers.get("Origin"); if (o && new URL(o).host !== new URL(request.url).host) return json({}, 403);
  await criar(env.DB);
  const t = Date.now(), n = await env.DB.prepare("SELECT COUNT(*) n FROM erro WHERE t>?").bind(t - 15 * 60e3).first("n");
  if (n >= 10) return json({ erro: "muitas" }, 429);
  let senha = ""; try { senha = String((await request.json()).senha || "").slice(0, 200); } catch (_) {}
  if (!igual(await assina(env.PAINEL_SENHA, "s:" + senha), await assina(env.PAINEL_SENHA, "s:" + env.PAINEL_SENHA))) {
    await env.DB.prepare("INSERT INTO erro VALUES (?)").bind(t).run();
    return json({ erro: "senha" }, 401);
  }
  const ate = String(t + 30 * 864e5);
  return json({ ok: 1 }, 200, { "Set-Cookie": biscoito(ate + "." + await assina(env.PAINEL_SENHA, "c:" + ate), 30 * 86400) });
}
export const onRequestDelete = () => json({ ok: 1 }, 200, { "Set-Cookie": biscoito("", 0) });   // sair
export async function onRequestGet({ request, env }) {   // dados
  const f = falta(env); if (f) return json({ falta: f }, 503);
  const c = (/(?:^|; )bdb_painel=(\d+)\.([0-9a-f]+)/.exec(request.headers.get("Cookie") || "") || []);
  if (!c[1] || +c[1] < Date.now() || !igual(c[2], await assina(env.PAINEL_SENHA, "c:" + c[1]))) return json({ erro: "entrar" }, 401);
  await criar(env.DB);
  const q = +new URL(request.url).searchParams.get("dias"), dias = [1, 7, 30].includes(q) ? q : 7, d0 = dia(Date.now() - (dias - 1) * 864e5), p = (s) => env.DB.prepare(s).bind(d0);
  const [tot, pecas, dd, org, cel, ult] = (await env.DB.batch([
    p("SELECT tipo, COUNT(*) n FROM ev WHERE dia>=? GROUP BY tipo"),
    p("SELECT peca, SUM(tipo='peca') vista, SUM(tipo='comprar') comprar, SUM(tipo='compartilhar') comp FROM ev WHERE dia>=? AND peca<>'' GROUP BY peca ORDER BY vista DESC, comprar DESC"),
    p("SELECT dia, COUNT(*) n FROM ev WHERE dia>=? AND tipo='visita' GROUP BY dia"),
    p("SELECT origem, COUNT(*) n FROM ev WHERE dia>=? AND tipo='visita' GROUP BY origem ORDER BY n DESC"),
    p("SELECT cel, COUNT(*) n FROM ev WHERE dia>=? AND tipo='visita' GROUP BY cel"),
    p("SELECT s, MIN(t) t, MAX(origem) origem, MAX(cel) cel, GROUP_CONCAT(CASE WHEN peca<>'' THEN tipo||':'||peca WHEN tipo='whatsapp' THEN tipo END, ',') fez FROM (SELECT * FROM ev WHERE dia>=? ORDER BY t) GROUP BY dia, s ORDER BY t DESC LIMIT 40")
  ])).map((r) => r.results);
  const serie = []; for (let i = dias - 1; i >= 0; i--) { const k = dia(Date.now() - i * 864e5); serie.push([k, (dd.find((x) => x.dia === k) || { n: 0 }).n]); }
  return json({ dias, tot: Object.fromEntries(tot.map((x) => [x.tipo, x.n])), pecas, serie, org, cel, ult: ult.map(({ s, ...x }) => x) });
}
