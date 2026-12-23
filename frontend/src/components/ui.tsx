import { useEffect, useRef, type ComponentProps, type ReactNode } from "react";
import { Link } from "react-router";
import { Icon, type IconName } from "./Icon";

const looks = {
  primary: "bg-olive text-paper border-olive hover:bg-olive-dark",
  plain: "bg-paper text-ink border-line hover:bg-low",
  quiet: "bg-transparent text-soft border-transparent hover:text-ink hover:bg-low",
};
type Look = keyof typeof looks;

const shape = (look: Look, className: string) =>
  `inline-flex items-center justify-center gap-2 rounded-sm border px-3.5 py-1.5 type-label ` +
  `transition-colors duration-[120ms] disabled:cursor-not-allowed disabled:opacity-50 ${looks[look]} ${className}`;

export function Button({
  look = "plain",
  icon,
  className = "",
  children,
  ...rest
}: ComponentProps<"button"> & { look?: Look; icon?: IconName }) {
  return (
    <button type="button" className={shape(look, className)} {...rest}>
      {icon && <Icon name={icon} />}
      {children}
    </button>
  );
}

export function ButtonLink({
  look = "plain",
  className = "",
  ...rest
}: ComponentProps<typeof Link> & { look?: Look; className?: string }) {
  return <Link className={shape(look, className)} {...rest} />;
}

/** An action inside a card or heading, shown as text. */
export const textLink = "type-label-sm text-olive-dark underline-offset-4 hover:underline";

export const field =
  "w-full rounded-sm border border-line bg-paper px-3 py-2 type-body text-ink placeholder:text-soft";

export function Card({ className = "", ...rest }: ComponentProps<"article">) {
  return <article className={`rounded-md border border-line bg-paper p-5 ${className}`} {...rest} />;
}

export function PageHeader({
  title,
  above,
  below,
  children,
}: {
  title: string;
  above?: ReactNode;
  below?: ReactNode;
  children?: ReactNode;
}) {
  return (
    <header className="mb-8 flex flex-wrap items-end justify-between gap-4 border-b border-line pb-6">
      <div className="max-w-2xl">
        {above && <p className="mb-1 type-mono text-soft">{above}</p>}
        <h1 className="type-headline-lg">{title}</h1>
        {below && <p className="mt-1 text-soft">{below}</p>}
      </div>
      <div className="flex flex-wrap gap-3">{children}</div>
    </header>
  );
}

export function SectionTitle({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="mb-4 flex items-baseline justify-between gap-4 border-b border-line pb-2.5">
      <h2 className="type-headline-md">{title}</h2>
      {children}
    </div>
  );
}

export function Meter({
  value,
  label,
  tone = "olive",
}: {
  /** From 0 to 1. */
  value: number;
  label: string;
  tone?: "olive" | "terracotta";
}) {
  const percent = Math.round(Math.min(1, Math.max(0, value)) * 100);
  return (
    <div
      role="meter"
      aria-label={label}
      aria-valuenow={percent}
      aria-valuemin={0}
      aria-valuemax={100}
      className="h-1 overflow-hidden rounded-full bg-high"
    >
      <div
        className={`h-full rounded-full ${tone === "olive" ? "bg-olive" : "bg-terracotta"}`}
        style={{ width: `${percent}%` }}
      />
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return (
    <p className="rounded-md border border-dashed border-line px-5 py-8 text-center text-soft">
      {children}
    </p>
  );
}

export function Problem({ error }: { error: Error | null | undefined }) {
  if (!error) return null;
  return (
    <p role="alert" className="rounded-sm border border-error/40 bg-error-pale px-3 py-2 type-small text-error">
      {error.message}
    </p>
  );
}

export function Dialog({
  title,
  onClose,
  children,
}: {
  title: string;
  onClose: () => void;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);
  return (
    <dialog
      ref={ref}
      aria-label={title}
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
      className="m-auto w-full max-w-xl rounded-lg border border-line bg-paper p-6 text-ink backdrop:bg-ink/30"
    >
      <div className="mb-4 flex items-center justify-between">
        <h2 className="type-headline-sm">{title}</h2>
        <button type="button" aria-label="Close" onClick={onClose} className="text-soft hover:text-ink">
          <Icon name="close" />
        </button>
      </div>
      {children}
    </dialog>
  );
}
