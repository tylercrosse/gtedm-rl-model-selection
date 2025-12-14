import os
import glob

target_dir = "research/notebooks/exploration"
files = glob.glob(os.path.join(target_dir, "*.py"))

repo_root_line = "REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))"
plots_dir_line = 'PLOTS_DIR = os.path.join(REPO_ROOT, "report", "figures")'
makedirs_line = "os.makedirs(PLOTS_DIR, exist_ok=True)"

for file_path in files:
    with open(file_path, "r") as f:
        lines = f.readlines()

    new_lines = []
    modified = False
    skip_next = False

    for i, line in enumerate(lines):
        if skip_next:
            skip_next = False
            continue

        if 'PLOTS_DIR = "plots"' in line or "PLOTS_DIR = 'plots'" in line:
            # Replace simple assignment
            new_lines.append(repo_root_line + "\n")
            new_lines.append(plots_dir_line + "\n")
            new_lines.append(makedirs_line + "\n")
            modified = True
            # Check if next line is makedirs and skip it if so
            if i + 1 < len(lines) and "os.makedirs" in lines[i + 1]:
                skip_next = True
        elif "REPO_ROOT =" in line and "dirname" in line:
            # Replace existing REPO_ROOT definition if it has 3 dirnames (incorrect)
            if lines[i].count("dirname") == 3:
                new_lines.append(repo_root_line + "\n")
                modified = True
            else:
                new_lines.append(line)
        else:
            new_lines.append(line)

    if modified:
        with open(file_path, "w") as f:
            f.writelines(new_lines)
        print(f"Fixed {file_path}")
    else:
        print(f"No changes needed for {file_path}")
