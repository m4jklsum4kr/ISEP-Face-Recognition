from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_FACES = DATA_DIR / "sample_faces"


def _infer_subject_and_tail(stem: str) -> tuple[str, str]:
    """Infer subject token and tail from a filename stem.

    - If there is an underscore, use the first token as subject.
    - Else if JAFFE-style (e.g. KA.AN1.39), subject is first two letters,
      tail is the rest with dots replaced by underscores.
    - Else, treat the whole stem as subject, empty tail.
    """

    if "_" in stem:
        parts = stem.split("_")
        subject = parts[0]
        tail = "_".join(parts[1:])
        return subject, tail

    if "." in stem and len(stem) >= 3 and stem[0:2].isalpha() and stem[2] == ".":
        subject = stem[0:2]
        # everything after "XX."; replace remaining dots with underscores
        raw_tail = stem[3:]
        tail = raw_tail.replace(".", "_")
        return subject, tail

    # Fallback: whole stem is the subject, no tail
    return stem, ""


def rename_all_to_subject_index() -> None:
    """Rename all images in sample_faces to subject-index-based names.

    Examples:
        004_o_m_a_a.jpg      -> 004_01_o_m_a_a.jpg
        KA.AN1.39.tiff       -> KA_01_AN1_39.tiff
        subject01_happy.png  -> subject01_01_happy.png

    The subject token (first part) is preserved, a per-subject index is
    inserted after it, and the rest of the original stem is kept as tail.
    """

    if not SAMPLE_FACES.exists():
        print(f"[ERROR] sample_faces folder not found at {SAMPLE_FACES}")
        return

    files = sorted([p for p in SAMPLE_FACES.iterdir() if p.is_file()])
    if not files:
        print(f"[WARN] No files to rename in {SAMPLE_FACES}")
        return

    counters: dict[str, int] = {}

    for src in files:
        stem = src.stem
        suffix = src.suffix.lower()

        subject, tail = _infer_subject_and_tail(stem)
        counters[subject] = counters.get(subject, 0) + 1
        idx = counters[subject]

        idx_str = f"{idx:02d}"
        if tail:
            new_stem = f"{subject}_{idx_str}_{tail}"
        else:
            new_stem = f"{subject}_{idx_str}"

        dst = src.with_name(new_stem + suffix)

        if dst == src:
            continue

        if dst.exists():
            print(f"[WARN] Target already exists, skipping rename: {dst.name}")
            continue

        print(f"Renaming {src.name} -> {dst.name}")
        src.rename(dst)


def main() -> None:
    rename_all_to_subject_index()
    print("Done renaming all images in sample_faces to subject-index filenames.")


if __name__ == "__main__":
    main()
