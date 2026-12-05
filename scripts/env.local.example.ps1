# Copy to scripts\env.local.ps1 (git-ignored) to override the interpreter on this machine.
# Use it when the venv's python.exe cannot run (e.g. blocked by Device Guard / App Control):
# point LLM_PYTHON at the base interpreter and add the venv's site-packages to PYTHONPATH.
$LLM_PYTHON = "C:\path\to\python.exe"
$LLM_EXTRA_SITE_PACKAGES = "C:\path\to\venv\Lib\site-packages"
