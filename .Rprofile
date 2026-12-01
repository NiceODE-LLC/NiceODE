# /workspaces/PK-Analysis/.Rprofile

# 1. Manual Path Injection (Runs everywhere)
# Guarantees the library is attached even if renv is skipped or fails
renv_roots <- c(
  Sys.getenv("RENV_PATHS_LIBRARY", unset = ""),
  "/workspaces/PK-Analysis/renv/library"
)
renv_roots <- renv_roots[nzchar(renv_roots) & dir.exists(renv_roots)]
if (length(renv_roots) > 0) {
  r_ver <- paste0("R-", R.version$major, ".", sub("\\..*$", "", R.version$minor))
  r_plat <- R.version$platform
  renv_libs <- c(
    Sys.glob(file.path(renv_roots[1], "*", r_ver, r_plat)),
    file.path(renv_roots[1], r_ver, r_plat)
  )
  renv_libs <- renv_libs[dir.exists(renv_libs)]

  if (length(renv_libs) > 0 && !(renv_libs[1] %in% .libPaths())) {
    .libPaths(c(renv_libs[1], .libPaths()))
  }
}

# 2. Boot Full renv (Interactive Only)
# Skips activation during rpy2's headless 'Rscript' background checks to prevent 
# stdout leakage that causes Python 3.13 Errno 22 crashes.
if (interactive()) {
  renv_script <- "/workspaces/PK-Analysis/renv/activate.R"
  if (file.exists(renv_script)) {
    options(renv.config.startup.quiet = TRUE)
    source(renv_script)
  }
}
