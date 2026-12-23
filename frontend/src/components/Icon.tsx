import add from "@material-symbols/svg-400/outlined/add.svg?raw";
import check from "@material-symbols/svg-400/outlined/check.svg?raw";
import chevron_left from "@material-symbols/svg-400/outlined/chevron_left.svg?raw";
import chevron_right from "@material-symbols/svg-400/outlined/chevron_right.svg?raw";
import close from "@material-symbols/svg-400/outlined/close.svg?raw";
import compare_arrows from "@material-symbols/svg-400/outlined/compare_arrows.svg?raw";
import del from "@material-symbols/svg-400/outlined/delete.svg?raw";
import edit_note from "@material-symbols/svg-400/outlined/edit_note.svg?raw";
import forum from "@material-symbols/svg-400/outlined/forum.svg?raw";
import hub from "@material-symbols/svg-400/outlined/hub.svg?raw";
import library_books from "@material-symbols/svg-400/outlined/library_books.svg?raw";
import logout from "@material-symbols/svg-400/outlined/logout.svg?raw";
import menu_book from "@material-symbols/svg-400/outlined/menu_book.svg?raw";
import science from "@material-symbols/svg-400/outlined/science.svg?raw";
import search from "@material-symbols/svg-400/outlined/search.svg?raw";
import share from "@material-symbols/svg-400/outlined/share.svg?raw";
import upload_file from "@material-symbols/svg-400/outlined/upload_file.svg?raw";

const icons = {
  add,
  check,
  chevron_left,
  chevron_right,
  close,
  compare_arrows,
  delete: del,
  edit_note,
  forum,
  hub,
  library_books,
  logout,
  menu_book,
  science,
  search,
  share,
  upload_file,
};

export type IconName = keyof typeof icons;

export function Icon({ name, className = "" }: { name: IconName; className?: string }) {
  return (
    <span
      aria-hidden="true"
      className={`inline-block size-[18px] shrink-0 [&>svg]:size-full [&>svg]:fill-current ${className}`}
      // Files from the icon package, not user content.
      dangerouslySetInnerHTML={{ __html: icons[name] }}
    />
  );
}
