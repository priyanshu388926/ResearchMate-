import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "react-router";
import { api, unwrap, type Schemas } from "../api/client";
import { conversationQuery, conversationsQuery } from "../api/queries";

/** Asks a question and opens its conversation. */
export function useAsk() {
  const client = useQueryClient();
  const navigate = useNavigate();
  return useMutation({
    mutationFn: (question: Partial<Schemas["QuestionBody"]> & { question: string }) =>
      unwrap(
        api.POST("/research/runs", {
          body: { mode: "direct", preset: "hybrid_rerank", use_cache: true, filters: {}, ...question },
        }),
      ),
    onSuccess: async (run, { filters }) => {
      await Promise.all([
        client.invalidateQueries({ queryKey: conversationsQuery.queryKey, exact: true }),
        client.invalidateQueries({ queryKey: conversationQuery(run.conversation_id).queryKey }),
      ]);
      void navigate(`/room/${run.conversation_id}`, {
        state: { papers: filters?.document_ids ?? [] },
      });
    },
  });
}
