import { useQuery } from "@tanstack/react-query";
import { lazy, Suspense } from "react";
import { BrowserRouter, Route, Routes } from "react-router";
import { ApiError } from "./api/client";
import { meQuery } from "./api/queries";
import { Layout, Page } from "./components/Layout";
import { Problem } from "./components/ui";
import { Compare } from "./pages/Compare";
import { Desk } from "./pages/Desk";
import { Experiments } from "./pages/Experiments";
import { Papers } from "./pages/Papers";
import { Review } from "./pages/Review";
import { Reviews } from "./pages/Reviews";
import { Room } from "./pages/Room";
import { SignIn } from "./pages/SignIn";

// The PDF renderer and the graph layout are large and only needed on their own screens.
const Reader = lazy(() => import("./pages/Reader").then((m) => ({ default: m.Reader })));
const KnowledgeMap = lazy(() =>
  import("./pages/KnowledgeMap").then((m) => ({ default: m.KnowledgeMap })),
);

export function App() {
  const { data: me, error, isPending, isFetching } = useQuery(meQuery);
  if (isPending && isFetching) return null;
  if (!me) {
    if (error && !(error instanceof ApiError && error.status === 401)) {
      return (
        <Page>
          <Problem error={error} />
        </Page>
      );
    }
    return <SignIn />;
  }
  return (
    <BrowserRouter>
      <Suspense>
        <Routes>
          <Route element={<Layout />}>
            <Route index element={<Desk />} />
            <Route path="papers" element={<Papers />} />
            <Route path="papers/:id" element={<Reader />} />
            <Route path="room/:id?" element={<Room />} />
            <Route path="compare" element={<Compare />} />
            <Route path="reviews" element={<Reviews />} />
            <Route path="reviews/:id" element={<Review />} />
            <Route path="map" element={<KnowledgeMap />} />
            <Route path="experiments" element={<Experiments />} />
            <Route path="*" element={<Page>This page does not exist.</Page>} />
          </Route>
        </Routes>
      </Suspense>
    </BrowserRouter>
  );
}
