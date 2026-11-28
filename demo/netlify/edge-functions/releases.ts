export default async (request: Request): Promise<Response> => {
  const url = new URL(request.url);
  const subpath = url.pathname.replace(/^\/releases\//, "");
  if (!subpath) {
    return new Response("Missing asset path", { status: 400 });
  }

  const target = `https://storage.googleapis.com/zerospeech-checkpoints/spool-demo/${subpath}${url.search}`;
  const upstream = await fetch(target, { redirect: "follow", cache: "no-store" });

  const headers = new Headers(upstream.headers);
  headers.set("Access-Control-Allow-Origin", "*");
  headers.set("Cross-Origin-Resource-Policy", "cross-origin");
  if (subpath.endsWith(".json")) {
    headers.set("Cache-Control", "no-store");
  }

  return new Response(upstream.body, {
    status: upstream.status,
    statusText: upstream.statusText,
    headers,
  });
};
