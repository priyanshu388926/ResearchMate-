import { useState } from "react";
import type { Schemas } from "../api/client";
import { titleOf } from "../lib/format";
import { field } from "./ui";

export const matches = (paper: Schemas["DocumentView"], text: string) =>
  `${paper.title} ${paper.filename} ${paper.authors.join(" ")} ${paper.topic}`
    .toLowerCase()
    .includes(text.trim().toLowerCase());

/** A filterable list of papers with checkboxes. */
export function PaperPicker({
  papers,
  selected,
  onChange,
  limit = Infinity,
}: {
  papers: Schemas["DocumentView"][];
  selected: string[];
  onChange: (ids: string[]) => void;
  limit?: number;
}) {
  const [filter, setFilter] = useState("");
  return (
    <div>
      <input
        type="search"
        aria-label="Filter papers"
        placeholder="Filter by title or author…"
        value={filter}
        onChange={(event) => {
          setFilter(event.target.value);
        }}
        className={field}
      />
      <ul className="mt-3 max-h-80 divide-y divide-line overflow-y-auto border-y border-line">
        {papers
          .filter((paper) => matches(paper, filter))
          .map((paper) => {
            const checked = selected.includes(paper.id);
            return (
              <li key={paper.id}>
                <label className="flex cursor-pointer items-start gap-3 py-2.5 pr-2">
                  <input
                    type="checkbox"
                    className="mt-1 accent-olive"
                    checked={checked}
                    disabled={!checked && selected.length >= limit}
                    onChange={() => {
                      onChange(
                        checked
                          ? selected.filter((id) => id !== paper.id)
                          : [...selected, paper.id],
                      );
                    }}
                  />
                  <span>
                    {titleOf(paper)}
                    <span className="block type-mono text-soft">
                      {[paper.year, paper.topic].filter(Boolean).join(" · ")}
                    </span>
                  </span>
                </label>
              </li>
            );
          })}
      </ul>
    </div>
  );
}
