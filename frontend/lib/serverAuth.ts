import { SignJWT } from "jose";

export const ALLOWED_TENANTS = ["eval_tenant", "sec_edgar_test_v2"] as const;
export type DemoTenant = (typeof ALLOWED_TENANTS)[number];

export function isAllowedTenant(val: unknown): val is DemoTenant {
  return typeof val === "string" && (ALLOWED_TENANTS as readonly string[]).includes(val);
}

export function getFastApiUrl(): string {
  return (process.env.FASTAPI_URL || ("http://" + "127.0.0.1:8000")).replace(/\/+$/, "");
}

export async function mintServerJwt(tenantId: DemoTenant): Promise<string> {
  const secretStr =
    process.env.JWT_SECRET || "filinglens-dev-hs256-secret-key-minimum-32-bytes";
  const key = new TextEncoder().encode(secretStr);
  const now = Math.floor(Date.now() / 1000);

  return new SignJWT({
    sub: `analyst@${tenantId}`,
    tenant_id: tenantId,
  })
    .setProtectedHeader({ alg: "HS256", typ: "JWT" })
    .setIssuedAt(now)
    .setExpirationTime(now + 300)
    .sign(key);
}
