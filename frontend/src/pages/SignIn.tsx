import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { api, unwrap } from "../api/client";
import { meQuery } from "../api/queries";
import { Button, Card, field, Problem } from "../components/ui";

export function SignIn() {
  const [isNew, setIsNew] = useState(false);
  const client = useQueryClient();
  const submit = useMutation({
    mutationFn: (form: FormData) => {
      const text = (name: string) => form.get(name) as string;
      const credentials = { email: text("email"), password: text("password") };
      return unwrap(
        isNew
          ? api.POST("/auth/register", { body: { ...credentials, display_name: text("name") } })
          : api.POST("/auth/login", { body: credentials }),
      );
    },
    onSuccess: ({ user }) => {
      client.setQueryData(meQuery.queryKey, user);
    },
  });
  return (
    <main className="mx-auto flex min-h-screen max-w-sm flex-col justify-center px-5">
      <h1 className="type-display">ResearchMate</h1>
      <p className="mt-1 mb-8 type-mono text-soft">The Research Atelier</p>
      <Card>
        <h2 className="mb-4 type-headline-sm">{isNew ? "Create an account" : "Sign in"}</h2>
        <form
          className="flex flex-col gap-4"
          onSubmit={(event) => {
            event.preventDefault();
            submit.mutate(new FormData(event.currentTarget));
          }}
        >
          {isNew && (
            <label className="type-label">
              Name
              <input name="name" required maxLength={120} autoComplete="name" className={`mt-1 ${field}`} />
            </label>
          )}
          <label className="type-label">
            Email
            <input name="email" type="email" required autoComplete="email" className={`mt-1 ${field}`} />
          </label>
          <label className="type-label">
            Password
            <input
              name="password"
              type="password"
              required
              minLength={10}
              maxLength={128}
              autoComplete={isNew ? "new-password" : "current-password"}
              className={`mt-1 ${field}`}
            />
            {isNew && <span className="type-small text-soft">At least 10 characters.</span>}
          </label>
          <Problem error={submit.error} />
          <Button look="primary" type="submit" disabled={submit.isPending}>
            {isNew ? "Create account" : "Sign in"}
          </Button>
        </form>
      </Card>
      <Button
        look="quiet"
        className="mt-3"
        onClick={() => {
          setIsNew(!isNew);
          submit.reset();
        }}
      >
        {isNew ? "I already have an account" : "Create an account"}
      </Button>
    </main>
  );
}
