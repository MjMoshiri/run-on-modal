# Recognizes our own subcommands; everything else passes through to real modal.
# Enable it by adding this line to ~/.bashrc or ~/.zshrc:
#   source /Users/mjmoshiri/opencode-on-modal/modal-wrapper.sh

modal() {
  if [ "$1" = "add" ]; then
    shift
    if [ -z "${2:-}" ]; then
      python3 /Users/mjmoshiri/opencode-on-modal/models.py "$1"                    # list, no container
    else
      command modal run /Users/mjmoshiri/opencode-on-modal/models.py --repo "$1" --file "$2"
    fi
  else
    command modal "$@"
  fi
}
