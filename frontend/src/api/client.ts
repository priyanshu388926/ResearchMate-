import createClient from "openapi-fetch";
import type { components, paths } from "./schema";

export type Schemas = components["schemas"];

export const api = createClient<paths>({ baseUrl: "/api" });

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

interface Reply<T> {
  data?: T;
  error?: unknown;
  response: Response;
}

/** Returns the body of a successful response and throws the API's error otherwise. */
export async function unwrap<T>(request: Promise<Reply<T>>): Promise<T> {
  const { data, error, response } = await request;
  if (response.ok) return data as T;
  const body = (typeof error === "object" ? error : null) as {
    code?: string;
    message?: string;
    fields?: { message: string }[];
  } | null;
  throw new ApiError(
    response.status,
    body?.code ?? "unavailable",
    body?.fields?.[0]?.message ?? body?.message ?? "The server cannot be reached. Try again soon.",
  );
}
