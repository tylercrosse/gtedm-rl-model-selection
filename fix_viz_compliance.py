import os
import glob
import re
import nbformat

TARGET_DIR = "research/notebooks/exploration"


def fix_python_file(file_path):
    with open(file_path, "r") as f:
        content = f.read()

    original_content = content

    # 1. Remove incorrect placement of plt.rcParams.update
    # It might have been placed after sns.set_palette
    content = content.replace(
        'sns.set_palette("husl")\nplt.rcParams.update(RCPARAMS_2COL)',
        'sns.set_palette("husl")',
    )

    # 2. Insert plt.rcParams.update AFTER RCPARAMS_2COL definition
    if (
        "RCPARAMS_2COL = {" in content
        and "plt.rcParams.update(RCPARAMS_2COL)" not in content
    ):
        # Find the end of the constants definition
        # We look for RCPARAMS_2COL = { ... }
        # The closing brace might be on a new line.
        match = re.search(r"RCPARAMS_2COL = \{.*?\}\n", content, re.DOTALL)
        if match:
            end_idx = match.end()
            content = (
                content[:end_idx]
                + "\nplt.rcParams.update(RCPARAMS_2COL)\n"
                + content[end_idx:]
            )

    # 3. Replace hardcoded figsize (idempotent)
    content = re.sub(
        r"figsize\s*=\s*\(\s*\d+\s*,\s*\d+\s*\)", "figsize=FIGSIZE_2COL", content
    )

    # 4. Update savefig filenames (idempotent-ish, checks for existing suffix)
    lines = content.splitlines()
    new_lines = []
    for line in lines:
        if "savefig" in line:
            # Check for literal strings
            line = re.sub(
                r'["\']([^"\']+\.)(pdf|png)["\']',
                lambda m: m.group(0).replace(f".{m.group(2)}", f"_2col.{m.group(2)}")
                if "_1col" not in m.group(0) and "_2col" not in m.group(0)
                else m.group(0),
                line,
            )
        new_lines.append(line)

    content = "\n".join(new_lines)

    if content != original_content:
        with open(file_path, "w") as f:
            f.write(content)
        print(f"Fixed {file_path}")
    else:
        print(f"No changes needed for {file_path}")


def fix_notebook_file(file_path):
    try:
        with open(file_path, "r") as f:
            nb = nbformat.read(f, as_version=4)

        modified = False

        for cell in nb.cells:
            if cell.cell_type == "code":
                original_source = cell.source

                # 1. Remove incorrect placement
                if (
                    'sns.set_palette("husl")\nplt.rcParams.update(RCPARAMS_2COL)'
                    in cell.source
                ):
                    cell.source = cell.source.replace(
                        'sns.set_palette("husl")\nplt.rcParams.update(RCPARAMS_2COL)',
                        'sns.set_palette("husl")',
                    )

                # 2. Insert after RCPARAMS_2COL definition
                # In notebooks, constants might be in a different cell or same cell.
                # If in same cell:
                if (
                    "RCPARAMS_2COL = {" in cell.source
                    and "plt.rcParams.update(RCPARAMS_2COL)" not in cell.source
                ):
                    match = re.search(
                        r"RCPARAMS_2COL = \{.*?\}\n", cell.source, re.DOTALL
                    )
                    if match:
                        end_idx = match.end()
                        cell.source = (
                            cell.source[:end_idx]
                            + "\nplt.rcParams.update(RCPARAMS_2COL)\n"
                            + cell.source[end_idx:]
                        )

                # 3. Replace hardcoded figsize
                cell.source = re.sub(
                    r"figsize\s*=\s*\(\s*\d+\s*,\s*\d+\s*\)",
                    "figsize=FIGSIZE_2COL",
                    cell.source,
                )

                # 4. Update savefig filenames
                if "savefig" in cell.source:
                    cell.source = re.sub(
                        r'["\']([^"\']+\.)(pdf|png)["\']',
                        lambda m: m.group(0).replace(
                            f".{m.group(2)}", f"_2col.{m.group(2)}"
                        )
                        if "_1col" not in m.group(0) and "_2col" not in m.group(0)
                        else m.group(0),
                        cell.source,
                    )

                if cell.source != original_source:
                    modified = True

        if modified:
            with open(file_path, "w") as f:
                nbformat.write(nb, f)
            print(f"Fixed {file_path}")
        else:
            print(f"No changes needed for {file_path}")

    except Exception as e:
        print(f"Error processing {file_path}: {e}")


def main():
    py_files = glob.glob(os.path.join(TARGET_DIR, "*.py"))
    ipynb_files = glob.glob(os.path.join(TARGET_DIR, "*.ipynb"))

    print("Fixing Python files...")
    for f in py_files:
        fix_python_file(f)

    print("\nFixing Notebook files...")
    for f in ipynb_files:
        fix_notebook_file(f)


if __name__ == "__main__":
    main()
