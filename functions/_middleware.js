// Cloudflare Pages middleware: RFC 9110 Accept: text/markdown negotiation,
// x-markdown-tokens, Content-Signal, RFC 8288 discovery Link headers, and
// authentic 404 for unknown /.well-known/* paths.

const CONTENT_SIGNAL = "ai-train=yes, search=yes, ai-input=yes";

const SITE_LINK_HEADER = [
  '</llms.txt>; rel="alternate"; type="text/markdown"',
  '</llms-full.txt>; rel="alternate"; type="text/markdown"',
  '</.well-known/agent-skills/index.json>; rel="service-doc"; type="application/json"',
  '</sitemap.xml>; rel="sitemap"; type="application/xml"',
].join(", ");

function parseAcceptRanges(acceptHeader) {
  if (!acceptHeader) return [];
  const ranges = [];
  for (const rawPart of acceptHeader.split(",")) {
    const pieces = rawPart.trim().split(";").map((s) => s.trim()).filter(Boolean);
    if (pieces.length === 0) continue;
    const media = pieces[0].toLowerCase();
    const slash = media.indexOf("/");
    if (slash <= 0 || slash === media.length - 1) continue;
    const type = media.slice(0, slash);
    const subtype = media.slice(slash + 1);
    let q = 1.0;
    let params = 0;
    for (const param of pieces.slice(1)) {
      const eq = param.indexOf("=");
      if (eq <= 0) continue;
      const key = param.slice(0, eq).trim().toLowerCase();
      const val = param.slice(eq + 1).trim();
      if (key === "q") {
        const parsed = Number.parseFloat(val);
        if (!Number.isNaN(parsed) && parsed >= 0 && parsed <= 1) q = parsed;
      } else {
        params += 1;
      }
    }
    const specificity = type === "*" ? 0 : subtype === "*" ? 1 : 2;
    ranges.push({ type, subtype, q, specificity, params });
  }
  return ranges;
}

function qualityFor(ranges, targetType, targetSubtype) {
  let bestSpec = -1;
  let bestParams = -1;
  let bestQ = 0;
  for (const r of ranges) {
    const matches =
      (r.type === "*" && r.subtype === "*") ||
      (r.type === targetType && r.subtype === "*") ||
      (r.type === targetType && r.subtype === targetSubtype);
    if (!matches) continue;
    if (
      r.specificity > bestSpec ||
      (r.specificity === bestSpec && r.params > bestParams) ||
      (r.specificity === bestSpec && r.params === bestParams && r.q > bestQ)
    ) {
      bestSpec = r.specificity;
      bestParams = r.params;
      bestQ = r.q;
    }
  }
  return bestSpec >= 0 ? bestQ : 0;
}

function wantsMarkdown(acceptHeader) {
  if (!acceptHeader) return false;
  const ranges = parseAcceptRanges(acceptHeader);
  if (ranges.length === 0) return false;
  const hasExplicitMd = ranges.some(
    (r) => r.type === "text" && (r.subtype === "markdown" || r.subtype === "x-markdown") && r.q > 0,
  );
  if (!hasExplicitMd) return false;
  const mdQ = Math.max(
    qualityFor(ranges, "text", "markdown"),
    qualityFor(ranges, "text", "x-markdown"),
  );
  const htmlQ = Math.max(
    qualityFor(ranges, "text", "html"),
    qualityFor(ranges, "application", "xhtml+xml"),
  );
  return mdQ > 0 && mdQ >= htmlQ;
}

function estimateMarkdownTokens(text) {
  return Math.max(1, Math.ceil(text.length / 4));
}

function markdownCandidates(pathname) {
  if (pathname === "/" || pathname === "/index.html" || pathname === "/index") {
    return ["/index.md", "/llms.txt"];
  }
  if (pathname.endsWith(".html")) {
    return [pathname.slice(0, -5) + ".md", "/llms.txt"];
  }
  if (pathname.endsWith("/")) {
    const stem = pathname.slice(0, -1);
    return [stem + "/index.md", stem + ".md", "/llms.txt"];
  }
  if (!pathname.includes(".", pathname.lastIndexOf("/"))) {
    return [pathname + ".md", "/llms.txt"];
  }
  return [];
}

function appendVaryAccept(headers) {
  const existing = headers.get("Vary");
  if (!existing) {
    headers.set("Vary", "Accept");
  } else if (!existing.toLowerCase().split(",").map((s) => s.trim()).includes("accept")) {
    headers.set("Vary", `${existing}, Accept`);
  }
}

export async function onRequest(context) {
  const { request, env } = context;
  const method = request.method.toUpperCase();
  const url = new URL(request.url);

  if ((method === "GET" || method === "HEAD") && url.pathname.startsWith("/.well-known/")) {
    const assetResp = await env.ASSETS.fetch(request);
    if (assetResp.status === 304) {
      return assetResp;
    }
    const ct = (assetResp.headers.get("Content-Type") || "").toLowerCase();
    if (assetResp.status === 404 || (assetResp.ok && ct.includes("text/html"))) {
      return new Response("Not Found\n", {
        status: 404,
        headers: {
          "Content-Type": "text/plain; charset=utf-8",
          "Cache-Control": "no-store",
          "X-Content-Type-Options": "nosniff",
        },
      });
    }
    return assetResp;
  }

  if ((method === "GET" || method === "HEAD") && wantsMarkdown(request.headers.get("Accept"))) {
    for (const candidate of markdownCandidates(url.pathname)) {
      const assetUrl = new URL(candidate, url.origin);
      const assetResp = await env.ASSETS.fetch(new Request(assetUrl.toString(), { method: "GET" }));
      const ct = (assetResp.headers.get("Content-Type") || "").toLowerCase();
      if (assetResp.ok && !ct.includes("text/html")) {
        const body = await assetResp.text();
        const headers = new Headers(assetResp.headers);
        headers.set("Content-Type", "text/markdown; charset=utf-8");
        headers.set("X-Content-Negotiation", "markdown");
        headers.set("x-markdown-tokens", String(estimateMarkdownTokens(body)));
        headers.set("Content-Signal", CONTENT_SIGNAL);
        headers.set("X-Content-Type-Options", "nosniff");
        headers.set("Access-Control-Allow-Origin", "*");
        headers.set("Cross-Origin-Resource-Policy", "cross-origin");
        headers.set("Link", SITE_LINK_HEADER);
        appendVaryAccept(headers);
        return new Response(method === "HEAD" ? null : body, {
          status: assetResp.status,
          headers,
        });
      }
    }
  }

  const response = await context.next();
  const contentType = (response.headers.get("Content-Type") || "").toLowerCase();
  if (contentType.includes("text/html")) {
    const headers = new Headers(response.headers);
    appendVaryAccept(headers);
    const existingLink = headers.get("Link") || "";
    if (!existingLink.includes("agent-skills")) {
      headers.set("Link", existingLink ? `${existingLink}, ${SITE_LINK_HEADER}` : SITE_LINK_HEADER);
    }
    if (!headers.has("Content-Signal")) {
      headers.set("Content-Signal", CONTENT_SIGNAL);
    }
    if (!headers.has("No-Vary-Search")) {
      headers.set("No-Vary-Search", "params");
    }
    if (!headers.has("Cross-Origin-Resource-Policy")) {
      headers.set("Cross-Origin-Resource-Policy", "same-origin");
    }
    return new Response(response.body, {
      status: response.status,
      statusText: response.statusText,
      headers,
    });
  }
  return response;
}
