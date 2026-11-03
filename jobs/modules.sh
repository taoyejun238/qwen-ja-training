# Load environment modules: `source jobs/modules.sh singularity/3.9.5 ...` (job scripts and login-node scripts).
# The cluster's base module, which must be loaded before its other modules, is site-specific and not in git:
# put `SITE_MODULES=<module name>` in jobs/site.local.sh. Without that file only the listed modules are loaded.
_site=$(dirname "${BASH_SOURCE[0]}")/site.local.sh
[ -f "${_site}" ] && source "${_site}"
module load ${SITE_MODULES:-} "$@"
unset _site
