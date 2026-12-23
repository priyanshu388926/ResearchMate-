/** Everything the screens read from the API. */
import { queryOptions, useQuery } from "@tanstack/react-query";
import { api, unwrap, type Schemas } from "./client";

const isBusy = (status: string) => status === "pending" || status === "processing";

/** Extraction and answers run in the background, so unfinished work is asked for again. */
const POLL_MS = 1500;

export const meQuery = queryOptions({
  queryKey: ["me"],
  queryFn: () => unwrap(api.GET("/auth/me")),
  retry: false,
  staleTime: Infinity,
});

export const papersQuery = queryOptions({
  queryKey: ["papers"],
  queryFn: () => unwrap(api.GET("/documents", { params: { query: { limit: 200 } } })),
  refetchInterval: (query) =>
    query.state.data?.items.some((paper) => isBusy(paper.status)) ? POLL_MS : false,
});

export const paperQuery = (id: string) =>
  queryOptions({
    queryKey: ["papers", id],
    queryFn: () =>
      unwrap(api.GET("/documents/{document_id}", { params: { path: { document_id: id } } })),
  });

export const readingsQuery = queryOptions({
  queryKey: ["readings"],
  queryFn: () => unwrap(api.GET("/readings")),
});

export const notesQuery = queryOptions({
  queryKey: ["notes"],
  queryFn: () => unwrap(api.GET("/notes")),
});

export const collectionsQuery = queryOptions({
  queryKey: ["collections"],
  queryFn: () => unwrap(api.GET("/collections")),
});

export const activityQuery = queryOptions({
  queryKey: ["activity"],
  queryFn: () => unwrap(api.GET("/activity")),
});

export const conversationsQuery = queryOptions({
  queryKey: ["conversations"],
  queryFn: () => unwrap(api.GET("/research/conversations")),
});

export const conversationQuery = (id: string) =>
  queryOptions({
    queryKey: ["conversations", id],
    queryFn: () =>
      unwrap(
        api.GET("/research/conversations/{conversation_id}", {
          params: { path: { conversation_id: id } },
        }),
      ),
    refetchInterval: (query) =>
      query.state.data?.some((run) => run.status === "running") ? POLL_MS : false,
  });

export const factsQuery = (ids: string[]) =>
  queryOptions({
    queryKey: ["facts", ids],
    queryFn: () =>
      unwrap(api.GET("/graph/facts", { params: { query: { document_ids: ids } } })),
    enabled: ids.length > 0,
  });

export interface GraphFilter {
  topic?: string;
  document_ids?: string[];
  kinds?: Schemas["EntityKind"][];
  min_papers?: number;
}

export const graphQuery = (filter: GraphFilter) =>
  queryOptions({
    queryKey: ["graph", filter],
    queryFn: () => unwrap(api.GET("/graph", { params: { query: filter } })),
  });

export const reviewsQuery = queryOptions({
  queryKey: ["reviews"],
  queryFn: () => unwrap(api.GET("/reviews")),
});

export const reviewQuery = (id: string) =>
  queryOptions({
    queryKey: ["reviews", id],
    queryFn: () =>
      unwrap(api.GET("/reviews/{review_id}", { params: { path: { review_id: id } } })),
    refetchInterval: (query) => (query.state.data?.status === "running" ? POLL_MS : false),
  });

export const evaluationQuery = queryOptions({
  queryKey: ["evaluation"],
  queryFn: () => unwrap(api.GET("/evaluation")),
});

export const labelsQuery = queryOptions({
  queryKey: ["evaluation", "questions"],
  queryFn: () => unwrap(api.GET("/evaluation/questions")),
});

export const labelQuery = (id: string) =>
  queryOptions({
    queryKey: ["evaluation", "questions", id],
    queryFn: () =>
      unwrap(
        api.GET("/evaluation/questions/{question_id}", { params: { path: { question_id: id } } }),
      ),
  });

export function usePapers(): Schemas["DocumentView"][] {
  return useQuery(papersQuery).data?.items ?? [];
}
