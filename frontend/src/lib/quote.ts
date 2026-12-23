const letters = (text: string) => text.normalize("NFKC").toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");

/**
 * The positions of the text pieces that contain a quote. Line breaks, hyphens and spacing differ
 * between the stored passage and the PDF, so only letters and digits are compared.
 */
export function findQuote(pieces: readonly string[], quote: string): number[] {
  const wanted = letters(quote);
  if (!wanted) return [];
  let all = "";
  const spans = pieces.map((piece) => {
    const start = all.length;
    all += letters(piece);
    return [start, all.length] as const;
  });
  // A quote can continue on the next page. Its beginning is then enough.
  for (const length of [wanted.length, 60, 30]) {
    if (length > wanted.length) continue;
    const from = all.indexOf(wanted.slice(0, length));
    if (from >= 0) {
      const to = length === wanted.length ? from + length : Math.min(all.length, from + wanted.length);
      return spans.flatMap(([start, end], i) => (end > from && start < to && end > start ? [i] : []));
    }
  }
  return [];
}
