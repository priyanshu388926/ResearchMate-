import { useQuery, useQueryClient } from "@tanstack/react-query";
import { NavLink, Outlet } from "react-router";
import { api, unwrap } from "../api/client";
import { meQuery, notesQuery, papersQuery } from "../api/queries";
import { plural } from "../lib/format";
import { Icon, type IconName } from "./Icon";

const places: [string, string, IconName][] = [
  ["/", "Research Desk", "menu_book"],
  ["/papers", "My Papers", "library_books"],
  ["/room", "Research Room", "forum"],
  ["/compare", "Comparisons", "compare_arrows"],
  ["/reviews", "Literature Reviews", "edit_note"],
  ["/map", "Knowledge Map", "hub"],
  ["/experiments", "Experiments", "science"],
];

export function Layout() {
  const { data: me } = useQuery(meQuery);
  const { data: papers } = useQuery(papersQuery);
  const { data: notes } = useQuery(notesQuery);
  const client = useQueryClient();
  const signOut = async () => {
    await unwrap(api.POST("/auth/logout"));
    client.clear();
    // A full reload also drops everything the screens keep in memory.
    window.location.assign("/");
  };
  return (
    <div className="flex min-h-screen flex-col md:h-screen md:flex-row">
      <aside aria-label="Sidebar" className="flex shrink-0 flex-col justify-between gap-4 border-b border-line p-4 md:w-[236px] md:overflow-y-auto md:border-r md:border-b-0 md:p-6">
        <div className="flex flex-col gap-3 md:gap-8">
          <NavLink to="/" className="flex flex-col gap-0.5">
            <span className="type-headline-sm">ResearchMate</span>
            <span className="type-mono text-soft">The Research Atelier</span>
          </NavLink>
          <nav aria-label="Workspace" className="flex gap-1 overflow-x-auto md:flex-col">
            {places.map(([to, name, icon]) => (
              <NavLink
                key={to}
                to={to}
                end={to === "/"}
                className={({ isActive }) =>
                  `flex shrink-0 items-center gap-3 rounded-sm border px-3 py-2 type-label transition-colors duration-[120ms] ${
                    isActive
                      ? "border-line bg-paper [&>span:first-child]:text-olive"
                      : "border-transparent text-soft hover:bg-low hover:text-ink"
                  }`
                }
              >
                <Icon name={icon} />
                {name}
              </NavLink>
            ))}
          </nav>
        </div>
        <div className="hidden items-end justify-between gap-2 border-t border-line pt-4 md:flex">
          <div className="min-w-0">
            <p className="truncate type-label-sm">{me?.display_name}</p>
            <p className="type-mono text-soft">
              {plural(papers?.total ?? 0, "paper")} · {plural(notes?.length ?? 0, "note")}
            </p>
          </div>
          <button type="button" aria-label="Sign out" title="Sign out" onClick={() => void signOut()} className="text-soft hover:text-ink">
            <Icon name="logout" />
          </button>
        </div>
      </aside>
      <main className="min-w-0 flex-1 md:overflow-y-auto">
        <Outlet />
      </main>
    </div>
  );
}

export function Page({ children }: { children: React.ReactNode }) {
  return <div className="mx-auto max-w-[1080px] px-5 py-8 md:px-10">{children}</div>;
}
