# Privacy

Videos, photos, frames, masks, landmarks, meshes and renders of a real person are private, including untextured gray renders. The pipeline makes no network requests. Only installing dependencies uses the network.

## Where things go

- Originals: `~/portrait3d-captures/`, outside the repository.
- Results of real captures: `runs/private/`. Git ignores all of `runs/` and common media and mesh formats.
- Print files (STL, 3MF) and slicer output of a real person: also `runs/private/`. They are never pushed to GitHub.
- GitHub: code and documentation only. Check the file list before every push.
- Tests and `demo` use generated footage only.

The terminal shows counts and advice, never image content. `manifest.json`, `frames.csv` and `report.html` contain file names, capture times and camera models, so treat them as private too. GPS position, serial numbers and owner names are not copied from the originals.

## Coding assistants

`.claude/settings.json` denies Claude Code's file reading tool access to `runs/private/` and `~/portrait3d-captures/`. **This is a guard against accidents, not a security boundary:**

- Shell commands and scripts run as you and may still open those files.
- The rule covers only those two locations.
- Anything you paste or attach to a chat is sent to the service.

For stronger protection, run real captures in a separate terminal, or keep them under another user account or in an encrypted volume that is not mounted while an assistant is running. When reporting a problem, share the terminal summary, not images or the report.
