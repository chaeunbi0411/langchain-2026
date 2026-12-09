"""Place original course ZIP files in a separate folder and pass its path."""
from pathlib import Path
import re, sys, zipfile, shutil

ROOT = Path(__file__).resolve().parent / "my_data"
SUPPORTED = {".pdf", ".pptx", ".docx", ".md", ".txt", ".csv"}
def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("lecture_zips")
    total = 0
    for archive in sorted(src.glob("*.zip")):
        match = re.fullmatch(r"([123]학년)([12]학기)_(.+?)(?:\(\d+\))?", archive.stem)
        if not match:
            print("SKIP name:", archive.name)
            continue
        year, semester, subject = match.groups()
        dest = ROOT / year / semester / subject
        try:
            with zipfile.ZipFile(archive) as z:
                for item in z.infolist():
                    if item.is_dir():
                        continue
                    name = item.filename.replace("\\", "/")
                    # Some Windows archives use Korean CP949 without the UTF-8 flag.
                    if not item.flag_bits & 0x800:
                        try:
                            name = name.encode("cp437").decode("cp949")
                        except (UnicodeError, UnicodeEncodeError):
                            pass
                    rel = Path(name)
                    if rel.is_absolute() or ".." in rel.parts or any(":" in x for x in rel.parts):
                        continue
                    if rel.suffix.lower() not in SUPPORTED:
                        print("SKIP format:", subject, rel.name)
                        continue
                    target = dest / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(item) as f, target.open("wb") as t:
                        shutil.copyfileobj(f, t)
                    total += 1
            print("OK:", archive.name)
        except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
            print("ERROR:", archive.name, exc)
    print("Extracted:", total, "files ->", ROOT)
if __name__ == "__main__":
    main()
