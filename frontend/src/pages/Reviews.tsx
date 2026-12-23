import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useNavigate } from "react-router";
import { api, unwrap } from "../api/client";
import { reviewsQuery, usePapers } from "../api/queries";
import { Page } from "../components/Layout";
import { PaperPicker } from "../components/PaperPicker";
import { Button, Card, Dialog, Empty, field, PageHeader, Problem } from "../components/ui";
import { relativeDay } from "../lib/format";

export function Reviews() {
  const { data: reviews, error } = useQuery(reviewsQuery);
  const [isStarting, setIsStarting] = useState(false);
  return (
    <Page>
      <PageHeader title="Literature Reviews" below="Drafts written section by section from your papers, with every citation checked.">
        <Button look="primary" icon="add" onClick={() => { setIsStarting(true); }}>New review</Button>
      </PageHeader>
      <Problem error={error} />
      {reviews?.length === 0 && <Empty>Start a review from a research question, or send an answer here from the Research Room.</Empty>}
      <div className="grid gap-5 sm:grid-cols-2">
        {reviews?.map((review) => (
          <Card key={review.id}>
            <p className="flex justify-between type-mono text-soft">
              <span className={review.status === "succeeded" ? "" : "text-clay"}>
                {{ running: "Writing…", succeeded: "Draft", failed: "Stopped early" }[review.status]}
              </span>
              <span>Edited {relativeDay(review.updated_at)}</span>
            </p>
            <h2 className="mt-1.5 type-headline-sm">
              <Link to={`/reviews/${review.id}`} className="hover:underline">{review.title}</Link>
            </h2>
          </Card>
        ))}
      </div>
      {isStarting && <NewReview onClose={() => { setIsStarting(false); }} />}
    </Page>
  );
}

function NewReview({ onClose }: { onClose: () => void }) {
  const navigate = useNavigate();
  const client = useQueryClient();
  const papers = usePapers().filter((paper) => paper.status === "ready");
  const [selected, setSelected] = useState<string[]>([]);
  const start = useMutation({
    mutationFn: (form: FormData) =>
      unwrap(
        api.POST("/reviews", {
          body: {
            question: form.get("question") as string,
            title: form.get("title") as string,
            document_ids: selected.length ? selected : null,
          },
        }),
      ),
    onSuccess: async (review) => {
      await client.invalidateQueries({ queryKey: reviewsQuery.queryKey, exact: true });
      void navigate(`/reviews/${review.id}`);
    },
  });
  return (
    <Dialog title="New literature review" onClose={onClose}>
      <form
        className="flex flex-col gap-4"
        onSubmit={(event) => {
          event.preventDefault();
          start.mutate(new FormData(event.currentTarget));
        }}
      >
        <label className="type-label">
          Research question
          <textarea name="question" required maxLength={2000} rows={2} className={`mt-1 ${field}`} />
        </label>
        <label className="type-label">
          Title (optional)
          <input name="title" maxLength={300} className={`mt-1 ${field}`} />
        </label>
        <div>
          <p className="mb-1 type-label">Papers (all papers if none is selected)</p>
          <PaperPicker papers={papers} selected={selected} onChange={setSelected} />
        </div>
        <Problem error={start.error} />
        <Button look="primary" type="submit" disabled={start.isPending}>Write a draft</Button>
      </form>
    </Dialog>
  );
}
