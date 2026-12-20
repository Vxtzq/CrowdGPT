# Notes for the changelog

Every change that people running the program will notice comes with a short note in
`changes/next/`. When a release is signed, the changelog workflow moves the notes into
`CHANGELOG.md`, the changelog page on the site and the GitHub release, and empties the folder.

Name the file after the pull request and the kind of change, for example `332.fixed.md`.
The kinds are `new`, `changed`, `fixed`, `removed` and `security`. A change made over several
pull requests can list them all, as in `270-272-273.fixed.md`.

Write one to three plain sentences about what someone using CrowdGPT will notice, in British
English like the rest of the site, ending with a full stop. Leave out the pull request number,
it comes from the file name. Backticks mark commands and options, such as `--doctor`. No HTML,
links or headings.

A security fix says what got safer, never how it could be attacked.

    Uploading a finished task over a slow connection no longer fails halfway.

A change pushed straight to `main` without a note is listed by the title of its commit, so give
it a title that tells people what changed. Titles such as `Update client.py` are left out. The
text can be improved later in `CHANGELOG.md`, and the page and the GitHub release follow.

Tests, CI, documentation and site changes need no note. `python scripts/changelog.py check`
tells you if a note is not in the right form.

`changes/server/CHANGELOG.md` is a copy of the server's changelog, which the same workflow fetches
from CrowdGPT-Server every hour. Edit the server's own `CHANGELOG.md` instead, the copy is
overwritten.
