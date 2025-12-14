import os

file_path = "research/notebooks/exploration/learner_trajectories.ipynb"

with open(file_path, "r") as f:
    content = f.read()

target = "\"    filename = f\\\"trajectories_{group_name.lower().replace(' ', '_')}.png\\\"\\n\","
replacement = '"    base_filename = f\\"trajectories_{group_name.lower().replace(\' \', \'_\')}\\"\\n",\n    "    plt.savefig(os.path.join(PLOTS_DIR, base_filename + \\".pdf\\"))\\n",\n    "    plt.savefig(os.path.join(PLOTS_DIR, base_filename + \\".png\\"), dpi=300)\\n",'

if target in content:
    new_content = content.replace(target, replacement)
    with open(file_path, "w") as f:
        f.write(new_content)
    print("Successfully patched learner_trajectories.ipynb")
else:
    print("Target string not found in learner_trajectories.ipynb")
    # Print a snippet to debug
    start_index = content.find("trajectories_")
    if start_index != -1:
        print(f"Found nearby content: {content[start_index - 50 : start_index + 100]}")
