import * as pdfjs from "pdfjs-dist";
import workerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { useEffect, useRef, useState } from "react";
import { findQuote } from "../lib/quote";

pdfjs.GlobalWorkerOptions.workerSrc = workerUrl;

export type Pdf = pdfjs.PDFDocumentProxy;

export function usePdf(url: string): { pdf?: Pdf; error?: Error } {
  const [state, setState] = useState<{ pdf?: Pdf; error?: Error }>({});
  useEffect(() => {
    const task = pdfjs.getDocument({ url, withCredentials: true });
    let isCurrent = true;
    task.promise.then(
      (pdf) => {
        if (isCurrent) setState({ pdf });
      },
      (error: unknown) => {
        if (isCurrent) setState({ error: error instanceof Error ? error : new Error("The PDF cannot be opened.") });
      },
    );
    return () => {
      isCurrent = false;
      void task.destroy();
    };
  }, [url]);
  return state;
}

/** One page with selectable text. The quote is marked if it is on the page. */
export function PdfPage({
  pdf,
  number,
  width,
  quote,
}: {
  pdf: Pdf;
  number: number;
  width: number;
  quote: string;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const layer = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width, height: width * 1.294 });

  useEffect(() => {
    let isCurrent = true;
    let drawing: pdfjs.RenderTask | undefined;
    async function draw() {
      const page = await pdf.getPage(number);
      if (!isCurrent || !canvas.current || !layer.current) return;
      const scale = width / page.getViewport({ scale: 1 }).width;
      const viewport = page.getViewport({ scale });
      const density = window.devicePixelRatio || 1;
      canvas.current.width = Math.floor(viewport.width * density);
      canvas.current.height = Math.floor(viewport.height * density);
      setSize({ width: viewport.width, height: viewport.height });
      layer.current.style.setProperty("--total-scale-factor", String(scale));
      drawing = page.render({
        canvas: canvas.current,
        viewport,
        transform: [density, 0, 0, density, 0, 0],
      });
      layer.current.replaceChildren();
      const text = new pdfjs.TextLayer({
        textContentSource: await page.getTextContent(),
        container: layer.current,
        viewport,
      });
      await Promise.all([drawing.promise, text.render()]);
      for (const index of findQuote(text.textContentItemsStr, quote)) {
        text.textDivs[index]?.classList.add("quoted");
      }
      layer.current.querySelector(".quoted")?.scrollIntoView({ block: "center" });
    }
    draw().catch((error: unknown) => {
      // Cancelled because the reader moved on to another page.
      if (isCurrent) throw error;
    });
    return () => {
      isCurrent = false;
      drawing?.cancel();
    };
  }, [pdf, number, width, quote]);

  return (
    <div className="relative mx-auto border border-line bg-white" style={size}>
      <canvas ref={canvas} className="size-full" aria-hidden="true" />
      <div ref={layer} className="text-layer" data-testid="page-text" />
    </div>
  );
}
