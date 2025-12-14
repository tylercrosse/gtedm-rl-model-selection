import nbformat
import os
import re

NOTEBOOKS_DIR = "research/notebooks/exploration"

CONSTANTS_BLOCK = """
# Set up plotting style
plt.style.use("ggplot")
sns.set_palette("husl")

# Standard Figure Sizes
FIGSIZE_1COL = (3.3, 2.5)
FIGSIZE_1COL_TALL = (3.3, 3.5)
FIGSIZE_2COL = (7.0, 3.5)
FIGSIZE_2COL_TALL = (7.0, 5.0)

# Standard Font Sizes
RCPARAMS_1COL = {
    "font.size": 16,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "figure.titlesize": 20,
}
RCPARAMS_2COL = {
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 16,
}
"""


def update_notebook(filepath):
    print(f"Updating {filepath}...")
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return

    modified = False

    for cell in nb.cells:
        if cell.cell_type == "code":
            source = cell.source

            # 1. Inject Constants
            # Check if we need to replace the style block
            if "plt.style.use(" in source and "FIGSIZE_1COL" not in source:
                # Regex to find the style setup block
                # Matches plt.style.use(...) followed optionally by sns.set_palette(...)
                pattern = r"plt\.style\.use\(.*?\)(\s+sns\.set_palette\(.*?\))?"
                match = re.search(pattern, source, re.DOTALL)

                if match:
                    # We found the style block, replace it with our full block
                    # But we need to be careful about indentation if it's inside a function?
                    # Usually these are top level.
                    # Let's check indentation of the match
                    start_idx = match.start()
                    # Find line start to check indentation
                    line_start = source.rfind("\n", 0, start_idx) + 1
                    indent = source[line_start:start_idx]

                    if not indent.strip():  # Top level
                        # We can safely replace
                        # But we should probably replace the whole lines to be clean
                        source = source.replace(match.group(0), CONSTANTS_BLOCK.strip())
                        modified = True
                    else:
                        print(
                            f"Skipping style injection in {filepath} due to indentation"
                        )

            # 2. Update savefig
            if "plt.savefig" in source:
                lines = source.split("\n")
                new_lines = []
                for line in lines:
                    # Check if it's a savefig call with .png
                    if (
                        "plt.savefig" in line
                        and ".png" in line
                        and ".pdf" not in source
                    ):
                        # .pdf check in source is to avoid double adding if run multiple times
                        # But checking source is too broad, it might be in another cell.
                        # Better to check if the previous line in new_lines is the pdf version?

                        # Create PDF line
                        pdf_line = line.replace(".png", ".pdf")
                        # Remove dpi argument from PDF line
                        pdf_line = re.sub(r",\s*dpi=\d+", "", pdf_line)
                        pdf_line = re.sub(r"dpi=\d+,?\s*", "", pdf_line)

                        # Check if we just added this line (idempotency)
                        if new_lines and new_lines[-1].strip() == pdf_line.strip():
                            new_lines.append(line)  # Just append original
                        else:
                            new_lines.append(pdf_line)
                            new_lines.append(line)
                        modified = True
                    else:
                        new_lines.append(line)
                source = "\n".join(new_lines)

            cell.source = source

    if modified:
        with open(filepath, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
        print(f"Saved updates to {filepath}")
    else:
        print(f"No changes needed for {filepath}")


def main():
    if not os.path.exists(NOTEBOOKS_DIR):
        print(f"Directory not found: {NOTEBOOKS_DIR}")
        return

    for filename in os.listdir(NOTEBOOKS_DIR):
        if filename.endswith(".ipynb"):
            update_notebook(os.path.join(NOTEBOOKS_DIR, filename))


if __name__ == "__main__":
    main()
