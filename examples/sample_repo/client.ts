// TypeScript SDK client for calling the Sample Service API.

export interface ProfileResponse {
  status: number;
  profile?: { user_id: string; email: string; plan: string };
  error?: string;
}

/** Fetch the authenticated user's profile from the gateway. */
export async function fetchProfileClient(baseUrl: string, token: string): Promise<ProfileResponse> {
  const res = await fetch(`${baseUrl}/profile`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  return (await res.json()) as ProfileResponse;
}
