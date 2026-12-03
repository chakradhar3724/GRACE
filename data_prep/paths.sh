# Shared paths for all Phase 1 scripts. Source this file; edit the two lines marked EDIT.
#   source data_prep/paths.sh

# EDIT: your group's project directory on CCR (check ColdFront)
export PROJ="${PROJ:-/projects/academic/shamsadp/cpeddave/grace}"
# EDIT: where you cloned the code (normally your home directory)
export CODE="${CODE:-$HOME/grace}"

export DATA="${DATA:-$PROJ/data}"     # extracted datasets (a job may point this at node-local scratch)
export RAW="${RAW:-$PROJ/data/_raw}"  # downloaded archives
export PACKED="${PACKED:-$PROJ/data/_packed}" # .tar files kept in project storage; jobs extract them to node-local scratch
export TOOLS="${TOOLS:-$PROJ/tools}"        # MMSegmentation + ProxyCLIP checkouts used only for their converters

if [[ "$PROJ" == *"<group>"* ]]; then
  echo "ERROR: set PROJ in data_prep/paths.sh (or export PROJ=...) before running." >&2
  return 1 2>/dev/null || exit 1
fi
mkdir -p "$DATA" "$RAW" "$PACKED" "$TOOLS"
